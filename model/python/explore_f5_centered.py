"""Targeted F5-centered contrast search with matched nested validation."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,pickle,time,hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_selection import f_classif
from threadpoolctl import threadpool_limits
from optimize_f1 import FEATURES,metric,threshold
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/f5_centered'
SELECTION_ID='F5Selection'
DESCRIPTION='F5-centered contrasts against the other 8 AS7341 channels; selection and scaling inside training folds'

def configs():
    cs=[dict(id='log_baseline',mode='log',weight=0.,k=0)]
    for mode in ['logdiff','share','normalized']:
        for k in [4,8]:
            for w in [.05,.1,.2,.35]:cs.append(dict(id=f'f5_{mode}_top{k}_w{w:g}',mode=mode,weight=w,k=k))
    return cs

def feats(X,mode):
    z=np.log1p(X);ix=[i for i in range(9) if i!=4]
    if mode=='log':return z
    if mode=='logdiff':d=z[:,ix]-z[:,[4]]
    elif mode=='share':
        q=X/np.maximum(X.sum(1,keepdims=True),1e-12);d=q[:,ix]-q[:,[4]]
    elif mode=='normalized':d=(X[:,ix]-X[:,[4]])/(X[:,ix]+X[:,[4]]+1.)
    else:raise ValueError(mode)
    return np.c_[z,d]

def fit(c,X,y,tr,seed,path):
    if path.exists():
        with path.open('rb') as f:s=pickle.load(f)
        assert s['config']==c and s['train_indices']==tr.tolist() and s['seed']==seed;return s
    v=feats(X,c['mode']);sc=StandardScaler().fit(v[tr]);z=sc.transform(v[tr]);
    if c['k']:
        d=z[:,9:];score=np.nan_to_num(f_classif(d,y[tr])[0]);sel=np.argsort(-score,kind='stable')[:c['k']];z=np.c_[z[:,:9],c['weight']*z[:,9+sel]]
    else:sel=np.array([],int)
    dist=cdist(z,z,'sqeuclidean');r=np.sqrt(np.partition(dist,40,axis=1)[:,40]);K=np.exp(-2*dist/np.maximum(r[:,None]*r[None,:],1e-8));m=SVC(C=2.,kernel='precomputed',class_weight={0:1.,1:2.},probability=True,random_state=seed).fit(K,y[tr])
    s=dict(config=c,scaler=sc,selected=sel.tolist(),train_features=z,radii=r,model=m,train_indices=tr.tolist(),seed=seed)
    with path.open('wb') as f:pickle.dump(s,f,pickle.HIGHEST_PROTOCOL)
    return s

def predict(s,X):
    c=s['config'];z=s['scaler'].transform(feats(X,c['mode']))
    if c['k']:
        z=np.c_[z[:,:9],c['weight']*z[:,9+np.asarray(s['selected'])]]
    d=cdist(z,s['train_features'],'sqeuclidean');rq=np.sqrt(np.partition(d,39,axis=1)[:,39]);K=np.exp(-2*d/np.maximum(rq[:,None]*s['radii'][None,:],1e-8));return s['model'].predict_proba(K)[:,1]

def stable_threshold(y,p,seed=62026):
    rng=np.random.default_rng(seed);groups=[np.flatnonzero(y==v) for v in [0,1]];values=[]
    for _ in range(160):
        ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]);values.append(threshold(y[ix],p[ix])[0])
    return float(np.median(values))

def worker(args):
    c,X,y,tr,te,prefix,fold=args;path=OUT/'cache'/f'{prefix}_{c["id"]}_selection.json'
    with threadpool_limits(limits=1):
        if path.exists():s=json.loads(path.read_text(encoding='utf-8'));assert s['selection_indices']==tr.tolist() and s['config']==c
        else:
            p=np.zeros(len(tr))
            for j,(it,iv) in enumerate(StratifiedKFold(5,shuffle=True,random_state=123).split(X[tr],y[tr]),1):p[iv]=predict(fit(c,X,y,tr[it],900+j,OUT/'cache'/f'{prefix}_{c["id"]}_inner{j}.pkl'),X[tr[iv]])
            t,f=threshold(y[tr],p);ts=stable_threshold(y[tr],p);s=dict(id=c['id'],config=c,probability=p.tolist(),selection_indices=tr.tolist(),threshold=t,stable_threshold=ts,inner_F1=f,inner_AUC=metric(y[tr],p,p>=t)['AUC']);path.write_text(json.dumps(s,indent=2),encoding='utf-8')
        q=predict(fit(c,X,y,tr,900+fold,OUT/'cache'/f'{prefix}_{c["id"]}_outer.pkl'),X[te]) if len(te) else None
        return s,q

def main():
    OUT.mkdir(exist_ok=True);(OUT/'cache').mkdir(exist_ok=True);df=pd.read_excel(ROOT/'data.xlsx');X=df[FEATURES].to_numpy(float);y=(df.MA>300).astype(int).to_numpy();cs=configs();manifest=dict(source_sha256=hashlib.sha256((ROOT/'data.xlsx').read_bytes()).hexdigest(),configs=cs,outer_seeds=[17,29],inner_seed=123,feature=DESCRIPTION)
    mp=OUT/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text(encoding='utf-8'))==manifest,'Data/configuration changed: use a separate output directory'
    mp.write_text(json.dumps(manifest,indent=2),encoding='utf-8');folds=[];reps=[];start=time.time()
    with ThreadPoolExecutor(max_workers=4) as pool,threadpool_limits(limits=1):
        for rep,seed in enumerate([17,29],1):
            pfull={};zfull={}
            for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y),1):
                prefix=f'rep{rep}_outer{fold}';ss=[];vv={}
                for s,p in pool.map(worker,[(c,X,y,tr,te,prefix,fold) for c in cs]):ss.append(s);vv[s['id']]=p
                for s in ss:
                    p=np.asarray(vv[s['id']]);pfull.setdefault(s['id'],np.zeros(len(y)))[te]=p;zfull.setdefault(s['id'],np.zeros(len(y),int))[te]=p>=s['threshold'];zfull.setdefault(s['id']+'_StableThreshold',np.zeros(len(y),int))[te]=p>=s['stable_threshold']
                # Frozen primary workflow: choose by inner F1, then compare 25% into existing reference.
                best=max(ss,key=lambda s:(s['inner_F1'],s['inner_AUC']));ref=np.load(ROOT/'outputs/f1_local_v2/refined'/f'candidate_oof_repeat{rep}.npz')['Fixed3BlendDiverseReference_0.75'][0,te];p=.75*ref+.25*vv[best['id']]
                from explore_modern_neural import reference as inner_reference
                localtrain=np.asarray(inner_reference(X,y,tr,prefix)['probability']);selectedtrain=np.asarray(json.loads((OUT/'cache'/f'{prefix}_{best["id"]}_selection.json').read_text())['probability']);blendtrain=.75*localtrain+.25*selectedtrain;t,f=threshold(y[tr],blendtrain);ts=stable_threshold(y[tr],blendtrain)
                pfull.setdefault(SELECTION_ID,np.zeros(len(y)))[te]=p;zfull.setdefault(SELECTION_ID,np.zeros(len(y),int))[te]=p>=t;zfull.setdefault(SELECTION_ID+'Stable',np.zeros(len(y),int))[te]=p>=ts;folds.append(dict(repeat=rep,fold=fold,selected=best['id'],threshold=t,stable_threshold=ts,**metric(y[te],p,p>=t)));print(prefix,best['id'],folds[-1]['F1'],'seconds',round(time.time()-start,1),flush=True)
            for c in cs:pfull[c['id']+'_StableThreshold']=pfull[c['id']]
            pfull[SELECTION_ID+'Stable']=pfull[SELECTION_ID]
            reps.append(dict(repeat=rep,selection_workflow=metric(y,pfull[SELECTION_ID],zfull[SELECTION_ID]),candidate_comparison=[dict(id=k,**metric(y,pfull[k],zfull[k])) for k in pfull]));np.savez_compressed(OUT/f'candidate_oof_repeat{rep}.npz',**{k:np.stack([pfull[k],zfull[k]]) for k in pfull});print('REPEAT',rep,reps[-1]['selection_workflow'],flush=True)
    result=dict(manifest=manifest,folds=folds,repeats=reps,selection_mean={k:float(np.mean([v['selection_workflow'][k] for v in reps])) for k in ['F1','AUC','precision','recall','FP','FN']});(OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print('COMPLETE',result['selection_mean'],flush=True)

if __name__=='__main__':main()
