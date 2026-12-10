"""Data-guided feature and MA-regression exploration with training-only selection."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,json,pickle,hashlib,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
if (ROOT/'.model_deps').exists():sys.path.insert(0,str(ROOT/'.model_deps'))
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from catboost import CatBoostClassifier,CatBoostRegressor
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import explore_extended_models as e
from optimize_f1 import FEATURES,metric,threshold
OUT=ROOT/'outputs/error_improved'

def features(X,mode):
    z=np.log1p(X);center=z[:,:8].mean(1,keepdims=True);shape=z-center
    if mode=='raw':return X
    if mode=='shape':return np.c_[z,shape,np.diff(z[:,:8],axis=1),z[:,8]-z[:,0],z[:,:8].std(1)]
    if mode=='pairwise':return np.c_[z,np.stack([z[:,i]-z[:,j] for i in range(9) for j in range(i+1,9)],axis=1)]
    if mode=='relative':return np.c_[shape,center,z[:,:8].std(1)]
    if mode=='dropF1':return X[:,1:]
    if mode=='dropIR':return X[:,:8]
    if mode=='residual':return z
    raise ValueError(mode)

def configurations():
    cs=[]
    for mode in ['shape','pairwise','relative','residual','dropF1','dropIR']:
        for depth in [4,7]:cs.append(dict(id=f'Cat_{mode}_d{depth}',kind='classifier',mode=mode,depth=depth,reg=5.))
    for mode in ['raw','shape','pairwise','relative']:
        for depth in [4,7]:cs.append(dict(id=f'RegressMA_{mode}_d{depth}',kind='regressor',mode=mode,depth=depth,reg=5.))
    for mode in ['shape','pairwise','relative','residual']:
        for kind in ['svm','logistic']:cs.append(dict(id=f'{kind}_{mode}',kind=kind,mode=mode))
    return cs

def fit(c,X,y,ma,ix,seed,path):
    if path.exists():
        with path.open('rb') as f:s=pickle.load(f)
        assert s['config']==c and s['train_indices']==ix.tolist() and s['seed']==seed;return s
    v=features(X,c['mode']);scaler=StandardScaler().fit(v[ix]);v=scaler.transform(v);pca=None
    if c['mode']=='residual':
        pca=PCA(n_components=1).fit(v[ix]);component=pca.transform(v);v=np.c_[v-pca.inverse_transform(component),component]
    if c['kind'] in ['classifier','regressor']:
        cls=CatBoostClassifier if c['kind']=='classifier' else CatBoostRegressor
        model=cls(iterations=300,depth=c['depth'],learning_rate=.035,l2_leaf_reg=c['reg'],random_seed=seed,thread_count=1,verbose=False,allow_writing_files=False)
    elif c['kind']=='svm':model=SVC(C=2.,gamma='scale',probability=True,random_state=seed)
    else:model=LogisticRegression(C=.5,max_iter=2000,random_state=seed)
    target=np.log1p(ma[ix]) if c['kind']=='regressor' else y[ix];model.fit(v[ix],target)
    s=dict(config=c,scaler=scaler,pca=pca,model=model,train_indices=ix.tolist(),seed=seed)
    with path.open('wb') as f:pickle.dump(s,f,pickle.HIGHEST_PROTOCOL)
    return s

def predict(s,X):
    v=s['scaler'].transform(features(X,s['config']['mode']))
    if s['pca'] is not None:
        component=s['pca'].transform(v);v=np.c_[v-s['pca'].inverse_transform(component),component]
    if s['config']['kind']=='regressor':return expit(s['model'].predict(v)-np.log(301.))
    return s['model'].predict_proba(v)[:,1]

def inner(c,X,y,ma,tr,prefix):
    path=OUT/'cache'/f'{prefix}_{c["id"]}_selection.json'
    if path.exists():
        s=json.loads(path.read_text());assert s['selection_indices']==tr.tolist();return s
    p=np.zeros(len(tr))
    for j,(it,iv) in enumerate(StratifiedKFold(5,shuffle=True,random_state=123).split(X[tr],y[tr]),1):
        s=fit(c,X,y,ma,tr[it],42+j,OUT/'cache'/f'{prefix}_{c["id"]}_inner{j}.pkl');p[iv]=predict(s,X[tr[iv]])
    t,f1=threshold(y[tr],p);s=dict(id=c['id'],family='DataGuided',members=[c['id']],threshold=t,inner_F1=f1,inner_AUC=metric(y[tr],p,p>=t)['AUC'],selection_indices=tr.tolist(),probability=p.tolist(),config=c)
    path.write_text(json.dumps(s,indent=2),encoding='utf-8');return s

def baseline_scores(X,y,tr,prefix,seed,fold):
    scores=[]
    for c in e.m.configurations()+e.configurations():
        folder=e.OUT if c in e.configurations() else e.OLD
        s=json.loads((folder/'cache'/f'{prefix}_{c["id"]}_selection.json').read_text())
        assert s['selection_indices']==tr.tolist();scores.append(s)
    return e.rank(scores,y[tr])

def rank(scores,y):
    scores=list(scores);base=next(s for s in scores if s['id']=='PreviousWorkflow')
    # Weights are prespecified; feature/model/threshold choices still training-only.
    for group,predicate in [('Shape',lambda s:s.get('config',{}).get('kind') in ['classifier','svm','logistic']),('MA',lambda s:s.get('config',{}).get('kind')=='regressor')]:
        best=max((s for s in scores if predicate(s)),key=lambda s:(s['inner_F1'],s['inner_AUC']))
        for w in [.25,.5,.75]:
            p=(1-w)*np.array(base['probability'])+w*np.array(best['probability']);t,f1=threshold(y,p)
            scores.append(dict(id=f'Blend{group}_w{w}',family='Blend',members=['PreviousWorkflow',best['id']],weights=[1-w,w],threshold=t,inner_F1=f1,inner_AUC=metric(y,p,p>=t)['AUC'],probability=p.tolist()))
    return sorted(scores,key=lambda s:(s['inner_F1'],s['inner_AUC']),reverse=True)

def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'cache').mkdir(exist_ok=True);e.m.OUT=e.OUT;e.m.estimator=e.estimator
    df=pd.read_excel(ROOT/'data.xlsx');X=df[FEATURES].to_numpy(float);ma=df.MA.to_numpy(float);y=(ma>300).astype(int);cs=configurations();lookup={c['id']:c for c in cs}
    old=json.loads((e.OUT/'results.json').read_text());manifest=dict(source_sha256=hashlib.sha256((ROOT/'data.xlsx').read_bytes()).hexdigest(),configs=cs,outer_seeds=[17,29],inner_folds=5,inner_seed=123,features=FEATURES,protocol='Repeated nested5x5; feature transform/PCA fitted only on fit rows; MA used as training target for regression only; compare matched previous workflow; exploratory after error diagnosis')
    mp=OUT/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest
    mp.write_text(json.dumps(manifest,indent=2),encoding='utf-8');folds=[];repeats=[];start=time.time()
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=3) as pool:
        for rep,seed in enumerate([17,29],1):
            pp=np.zeros(len(y));pr=np.zeros(len(y),int);refp=np.zeros(len(y));refpr=np.zeros(len(y),int);allp={};allpred={}
            for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y),1):
                prefix=f'rep{rep}_outer{fold}';br=baseline_scores(X,y,tr,prefix,seed,fold);bt=br[0];baseline=dict(bt,id='PreviousWorkflow',baseline_choice=bt['id'])
                expected=next(f for f in old['folds'] if f['repeat']==rep and f['fold']==fold);assert bt['id']==expected['selected'] and bt['threshold']==expected['threshold']
                scores=list(pool.map(lambda c:inner(c,X,y,ma,tr,prefix),cs));ranked=rank([baseline]+scores,y[tr]);top=ranked[0]
                bp=np.array(old['repeats'][rep-1]['selected_probability'])[te];base={'PreviousWorkflow':bp}
                def outer(c):return predict(fit(c,X,y,ma,tr,42+fold,OUT/'cache'/f'{prefix}_{c["id"]}_outer.pkl'),X[te])
                base.update(zip([c['id'] for c in cs],pool.map(outer,cs)))
                for s in ranked:
                    p=sum(w*base[id] for id,w in zip(s['members'],s.get('weights',[1.]))) if s['id']!='PreviousWorkflow' else bp
                    pred=p>=s['threshold'];allp.setdefault(s['id'],np.zeros(len(y)))[te]=p;allpred.setdefault(s['id'],np.zeros(len(y),int))[te]=pred
                pp[te]=allp[top['id']][te];pr[te]=allpred[top['id']][te];refp[te]=bp;refpr[te]=bp>=bt['threshold']
                row=dict(repeat=rep,fold=fold,train_indices=tr.tolist(),test_indices=te.tolist(),selected=top['id'],members=top['members'],weights=top.get('weights',[1.]),baseline_choice=bt['id'],threshold=top['threshold'],inner_F1=top['inner_F1'],**metric(y[te],pp[te],pr[te]))
                folds.append(row);(OUT/f'{prefix}.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
                print(prefix,top['id'],'F1',round(row['F1'],4),'FP',row['FP'],'FN',row['FN'],'elapsed',round(time.time()-start,1),flush=True)
            assert np.allclose(refp,old['repeats'][rep-1]['selected_probability']) and np.array_equal(refpr,old['repeats'][rep-1]['selected_prediction'])
            comparison=[dict(id=id,**metric(y,allp[id],allpred[id])) for id in allp]
            repeats.append(dict(repeat=rep,selection_workflow=metric(y,pp,pr),selected_probability=pp.tolist(),selected_prediction=pr.tolist(),candidate_comparison=comparison))
            np.savez_compressed(OUT/f'candidate_oof_repeat{rep}.npz',**{id:np.stack([allp[id],allpred[id]]) for id in allp})
            print('REPEAT',rep,json.dumps(repeats[-1]['selection_workflow']),flush=True)
        tr=np.arange(len(y));br=baseline_scores(X,y,tr,'final',17,'final');baseline=dict(br[0],id='PreviousWorkflow',baseline_choice=br[0]['id']);scores=list(pool.map(lambda c:inner(c,X,y,ma,tr,'final'),cs));ranked=rank([baseline]+scores,y);top=ranked[0];parts=[]
        for id in top['members'] if top['id']!='PreviousWorkflow' else ['PreviousWorkflow']:
            if id=='PreviousWorkflow':
                with (e.OUT/'extended_model.pkl').open('rb') as f:parts.append(dict(kind='baseline',saved=pickle.load(f)))
            else:parts.append(dict(kind='data_guided',saved=fit(lookup[id],X,y,ma,tr,42,OUT/'cache'/f'final_{id}.pkl')))
        deploy=dict(id=top['id'],feature_names=FEATURES,threshold=top['threshold'],parts=parts,weights=top.get('weights',[1.]))
        with (OUT/'error_improved_model.pkl').open('wb') as f:pickle.dump(deploy,f,pickle.HIGHEST_PROTOCOL)
    result=dict(manifest=manifest,repeats=repeats,folds=folds,selection_mean={k:float(np.mean([r['selection_workflow'][k] for r in repeats])) for k in ['F1','AUC','precision','recall','accuracy']},baseline_mean=old['selection_workflow_mean'],deployment={k:deploy[k] for k in ['id','threshold','weights']},final_ranking=[{k:v for k,v in s.items() if k not in ['probability','selection_indices']} for s in ranked])
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print('COMPLETE',json.dumps(result['selection_mean']),json.dumps(result['deployment']),flush=True)

if __name__=='__main__':main()
