"""Supplemental kernel and supervised distance models, using identical nested splits."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,pickle,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NeighborhoodComponentsAnalysis,KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
import explore_f1_frontier as b
from optimize_f1 import threshold,metric
ROOT=b.ROOT;OUT=ROOT/'outputs/f1_frontier/metric_models'

def configurations():
    cs=[]
    def add(kind,mode,**params):cs.append(dict(id=kind+'_'+mode+'_'+'_'.join(f'{k}{v}' for k,v in params.items()),kind=kind,mode=mode,params=params))
    for mode in ['log','clr_level']:
        for degree in [2,3]:add('Polynomial',mode,degree=degree)
    for mode in ['log','shape']:
        for gamma in [.03,.1]:add('Laplacian',mode,gamma=gamma)
    for dimensions in [3,5]:
        for k in [11,25]:add('NCA','log',dimensions=dimensions,k=k)
    for c in [8.,32.]:
        for gamma in [.03,.1,.3]:add('RBF','log',C=c,gamma=gamma)
    return cs

def fit(c,X,y,tr,seed,path):
    if path.exists():
        with path.open('rb') as f:s=pickle.load(f)
        assert s['config']==c and s['train_indices']==tr.tolist() and s['seed']==seed;return s
    scaler=StandardScaler().fit(b.features(X,c['mode'])[tr]);z=scaler.transform(b.features(X,c['mode'])[tr]);nca=None;reference=None;kind=c['kind'];q=c['params']
    if kind=='Polynomial':model=SVC(C=2.,kernel='poly',degree=q['degree'],gamma='scale',coef0=1.,class_weight={0:1.,1:2.},probability=True,random_state=seed)
    elif kind=='Laplacian':reference=z;z=np.exp(-q['gamma']*cdist(z,z,'cityblock'));model=SVC(C=2.,kernel='precomputed',probability=True,random_state=seed)
    elif kind=='RBF':model=SVC(C=q['C'],kernel='rbf',gamma=q['gamma'],probability=True,random_state=seed)
    elif kind=='NCA':
        nca=NeighborhoodComponentsAnalysis(n_components=q['dimensions'],init='pca',max_iter=80,tol=1e-5,random_state=seed).fit(z,y[tr]);z=nca.transform(z);model=KNeighborsClassifier(n_neighbors=q['k'],weights='distance',n_jobs=1)
    else:raise ValueError(kind)
    model.fit(z,y[tr]);s=dict(config=c,scaler=scaler,nca=nca,reference=reference,model=model,train_indices=tr.tolist(),seed=seed)
    with path.open('wb') as f:pickle.dump(s,f,pickle.HIGHEST_PROTOCOL)
    return s

def predict(s,X):
    z=s['scaler'].transform(b.features(X,s['config']['mode']))
    if s['nca'] is not None:z=s['nca'].transform(z)
    if s['reference'] is not None:z=np.exp(-s['config']['params']['gamma']*cdist(z,s['reference'],'cityblock'))
    return s['model'].predict_proba(z)[:,1]

def inner(c,X,y,tr,prefix):
    path=OUT/'cache'/f'{prefix}_{c["id"]}_selection.json'
    if path.exists():
        s=json.loads(path.read_text(encoding='utf-8'));assert s['selection_indices']==tr.tolist();return s
    pp=np.zeros(len(tr))
    for j,(it,iv) in enumerate(StratifiedKFold(5,shuffle=True,random_state=123).split(X[tr],y[tr]),1):
        pp[iv]=predict(fit(c,X,y,tr[it],42+j,OUT/'cache'/f'{prefix}_{c["id"]}_inner{j}.pkl'),X[tr[iv]])
    t,f=threshold(y[tr],pp);s=dict(id=c['id'],config=c,members=[c['id']],weights=[1.],operation='mean',threshold=t,inner_F1=f,inner_AUC=metric(y[tr],pp,pp>=t)['AUC'],probability=pp.tolist(),selection_indices=tr.tolist());path.write_text(json.dumps(s,indent=2),encoding='utf-8');return s

def main():
    OUT.mkdir(exist_ok=True,parents=True);(OUT/'cache').mkdir(exist_ok=True);df=pd.read_excel(ROOT/'data.xlsx');X=df[b.FEATURES].to_numpy(float);y=(df.MA>300).to_numpy(int);cs=configurations();repeats=[];folds=[];start=time.time()
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=2) as pool:
        for rep,seed in enumerate([17,29],1):
            allp={};allpred={}
            for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y),1):
                prefix=f'rep{rep}_outer{fold}';scores=list(pool.map(lambda c:inner(c,X,y,tr,prefix),cs));values={}
                for c in cs:values[c['id']]=predict(fit(c,X,y,tr,42+fold,OUT/'cache'/f'{prefix}_{c["id"]}_outer.pkl'),X[te])
                top=max(scores,key=lambda s:(s['inner_F1'],s['inner_AUC']));scores.append(dict(top,id='BestMetric'))
                for s in scores:
                    prob=values[s['members'][0]];allp.setdefault(s['id'],np.zeros(len(y)))[te]=prob;allpred.setdefault(s['id'],np.zeros(len(y),int))[te]=prob>=s['threshold']
                folds.append(dict(repeat=rep,fold=fold,train_indices=tr.tolist(),test_indices=te.tolist(),selected=top['id'],threshold=top['threshold'],inner_F1=top['inner_F1'],**metric(y[te],values[top['id']],values[top['id']]>=top['threshold'])));print('METRIC',prefix,top['id'],round(folds[-1]['F1'],4),'seconds',round(time.time()-start,1),flush=True)
            repeats.append(dict(repeat=rep,candidate_comparison=[dict(id=id,**metric(y,allp[id],allpred[id])) for id in allp]));np.savez_compressed(OUT/f'candidate_oof_repeat{rep}.npz',**{id:np.stack([allp[id],allpred[id]]) for id in allp})
        tr=np.arange(len(y));scores=list(pool.map(lambda c:inner(c,X,y,tr,'final'),cs));top=max(scores,key=lambda s:(s['inner_F1'],s['inner_AUC']));fitted=fit(top['config'],X,y,tr,42,OUT/'cache'/f'final_{top["id"]}.pkl')
        with (OUT/'best_metric_model.pkl').open('wb') as f:pickle.dump(dict(id=top['id'],threshold=top['threshold'],parts=[dict(kind='metric',saved=fitted)],weights=[1.],operation='mean',feature_names=b.FEATURES),f,pickle.HIGHEST_PROTOCOL)
    result=dict(configs=cs,folds=folds,repeats=repeats,deployment=dict(id=top['id'],threshold=top['threshold']),source_sha256=__import__('hashlib').sha256((ROOT/'data.xlsx').read_bytes()).hexdigest());(OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print('METRIC COMPLETE',json.dumps(result['deployment']),flush=True)

if __name__=='__main__':main()
