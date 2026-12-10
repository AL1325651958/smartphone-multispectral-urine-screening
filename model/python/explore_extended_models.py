"""Extend the existing nested5x5 experiment, reusing verified old caches."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys,json,pickle,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
if (ROOT/'.model_deps').exists():sys.path.insert(0,str(ROOT/'.model_deps'))
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import NuSVC
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF,ConstantKernel
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import explore_multimodel as m
from optimize_f1 import FEATURES,threshold,metric

OUT=ROOT/'outputs/extended_models';OLD=m.OUT
OLD_FACTORY=m.estimator
def configurations():
    cs=[]
    def add(family,**p):cs.append(dict(id=family+'_'+ '_'.join(f'{k}{v}' for k,v in p.items()),family=family,prep='log' if family in ['NuSVM','GaussianProcess'] else 'raw',params=p))
    for d in [3,5,7,9]:
        for reg in [3.,10.]:add('CatBoost',depth=d,reg=reg)
    for d in [2,4,6,8]:
        for reg in [3.,10.]:add('XGBoost',depth=d,reg=reg)
    for nu in [.1,.2]:
        for g in [.03,.15]:add('NuSVM',nu=nu,gamma=g)
    for length in [.5,1.,2.,4.]:add('GaussianProcess',length=length)
    return cs

def estimator(c,seed):
    f,p=c['family'],c['params']
    if f=='CatBoost':return CatBoostClassifier(iterations=220,depth=p['depth'],learning_rate=.035,l2_leaf_reg=p['reg'],random_seed=seed,thread_count=1,verbose=False,allow_writing_files=False)
    if f=='XGBoost':return XGBClassifier(n_estimators=220,max_depth=p['depth'],learning_rate=.035,reg_lambda=p['reg'],min_child_weight=4,subsample=.85,colsample_bytree=.9,tree_method='hist',n_jobs=1,random_state=seed,eval_metric='logloss')
    if f=='NuSVM':return NuSVC(nu=p['nu'],gamma=p['gamma'],probability=True,random_state=seed)
    if f=='GaussianProcess':return GaussianProcessClassifier(kernel=ConstantKernel(1.,constant_value_bounds='fixed')*RBF(p['length'],length_scale_bounds='fixed'),optimizer=None,max_iter_predict=100,n_jobs=1,random_state=seed)
    return OLD_FACTORY(c,seed)

def get_scores(c,X,y,tr,prefix,outer_seed,fold):
    if c['family'] not in ['CatBoost','XGBoost','NuSVM','GaussianProcess']:
        path=OLD/'cache'/f'{prefix}_{c["id"]}_selection.json'
        if path.exists():
            s=json.loads(path.read_text());assert s['selection_indices']==tr.tolist();return s
    return m.inner_candidate(c,X,y,tr,prefix,outer_seed,fold)

def rank(scores,y):
    scores=list(scores)
    for id,fs in m.VOTES+[('Vote_Cat_XGB_ET',['CatBoost','XGBoost','ExtraTrees']),('Vote_Cat_SVM_LGBM',['CatBoost','SVM','LightGBM']),('Vote_Cat_XGB_MLP',['CatBoost','XGBoost','MLP'])]:
        members=[max((s for s in scores if s['family']==f),key=lambda s:(s['inner_F1'],s['inner_AUC'])) for f in fs]
        p=np.mean([s['probability'] for s in members],0);t,f1=threshold(y,p)
        scores.append(dict(id=id,family='SoftVote',members=[s['id'] for s in members],threshold=t,inner_F1=f1,inner_AUC=metric(y,p,p>=t)['AUC'],probability=p.tolist()))
    return sorted(scores,key=lambda s:(s['inner_F1'],s['inner_AUC']),reverse=True)

def outer_prediction(c,X,y,tr,te,prefix,seed,fold):
    if c['family'] not in ['CatBoost','XGBoost','NuSVM','GaussianProcess']:
        if not all((OLD/'cache'/f'{prefix}_{c["id"]}_refit{rs}.pkl').exists() for rs in m.seedlist(c,fold)):
            return np.asarray(m.outer_base(c,X,y,tr,te,prefix,seed,fold)['probability'])
        probs=[]
        for rs in m.seedlist(c,fold):
            with (OLD/'cache'/f'{prefix}_{c["id"]}_refit{rs}.pkl').open('rb') as f:s=pickle.load(f)
            assert s['training']['train_indices']==tr.tolist();probs.append(m.predict(s,X[te]))
        return np.mean(probs,0)
    return np.asarray(m.outer_base(c,X,y,tr,te,prefix,seed,fold)['probability'])

def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'cache').mkdir(exist_ok=True);m.OUT=OUT;m.estimator=estimator
    df=pd.read_excel(ROOT/'data.xlsx');X=df[FEATURES].to_numpy(float);y=(df.MA>300).to_numpy(int)
    new=configurations();cs=m.configurations()+new;lookup={c['id']:c for c in cs}
    manifest=dict(source_sha256=hashlib.sha256((ROOT/'data.xlsx').read_bytes()).hexdigest(),new_candidates=new,reused_candidates=m.configurations(),outer_seeds=[17,29],inner_folds=5,inner_seed=123,protocol='Repeated nested5x5; reuse verified identical previous fits; train-only model and threshold selection')
    mp=OUT/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest
    mp.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    folds=[];repeats=[];start=time.time()
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=3) as pool:
        for rep,seed in enumerate([17,29],1):
            pp=np.zeros(len(y));pr=np.zeros(len(y),int);famp={};fampr={}
            for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y),1):
                prefix=f'rep{rep}_outer{fold}'
                scores=list(pool.map(lambda c:get_scores(c,X,y,tr,prefix,seed,fold),cs));ranked=rank(scores,y[tr]);chosen=ranked[0]
                topfamilies=[max((s for s in ranked if s['family']==family),key=lambda s:(s['inner_F1'],s['inner_AUC'])) for family in sorted({s['family'] for s in ranked})]
                needed={id for s in topfamilies+[chosen] for id in s['members']}
                probabilities=dict(zip(sorted(needed),pool.map(lambda id:outer_prediction(lookup[id],X,y,tr,te,prefix,seed,fold),sorted(needed))))
                row=dict(repeat=rep,outer_seed=seed,fold=fold,train_indices=tr.tolist(),test_indices=te.tolist(),selected=chosen['id'],members=chosen['members'],threshold=chosen['threshold'],inner_F1=chosen['inner_F1'],families=[])
                for s in topfamilies:
                    p=np.mean([probabilities[id] for id in s['members']],0);pred=p>=s['threshold']
                    famp.setdefault(s['family'],np.zeros(len(y)))[te]=p;fampr.setdefault(s['family'],np.zeros(len(y),int))[te]=pred
                    row['families'].append(dict(family=s['family'],selected=s['id'],threshold=s['threshold'],inner_F1=s['inner_F1'],**metric(y[te],p,pred)))
                p=np.mean([probabilities[id] for id in chosen['members']],0);pp[te]=p;pr[te]=p>=chosen['threshold'];row.update(metric(y[te],p,pr[te]));folds.append(row)
                (OUT/f'{prefix}.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
                print(prefix,chosen['id'],'F1',round(row['F1'],4),'elapsed',round(time.time()-start,1),flush=True)
            repeats.append(dict(repeat=rep,outer_seed=seed,selection_workflow=metric(y,pp,pr),selected_probability=pp.tolist(),selected_prediction=pr.tolist(),family_comparison=[dict(family=f,**metric(y,famp[f],fampr[f])) for f in famp]))
            print('REPEAT',rep,json.dumps(repeats[-1]['selection_workflow']),flush=True)
        ix=np.arange(len(y));scores=list(pool.map(lambda c:get_scores(c,X,y,ix,'final',17,'final'),cs));ranked=rank(scores,y);top=ranked[0];members=[]
        for id in top['members']:
            c=lookup[id];parts=[]
            for seed in m.seedlist(c,0):parts.append(m.fit_cached(c,X,y,ix,seed,OUT/'cache'/f'final_{id}_refit{seed}.pkl'))
            members.append(dict(id=id,parts=parts))
        deploy=dict(feature_names=FEATURES,id=top['id'],threshold=top['threshold'],members=members)
        with (OUT/'extended_model.pkl').open('wb') as f:pickle.dump(deploy,f)
    family=[]
    for f in {s['family'] for s in ranked}:
        rs=[next(v for v in r['family_comparison'] if v['family']==f) for r in repeats]
        family.append(dict(family=f,F1_repeat1=rs[0]['F1'],F1_repeat2=rs[1]['F1'],**{k+'_mean':float(np.mean([r[k] for r in rs])) for k in ['F1','AUC','precision','recall','accuracy']}))
    family.sort(key=lambda r:r['F1_mean'],reverse=True)
    result=dict(manifest=manifest,repeats=repeats,folds=folds,family_comparison=family,selection_workflow_mean={k+'_mean':float(np.mean([r['selection_workflow'][k] for r in repeats])) for k in ['F1','AUC','precision','recall','accuracy']},deployment={k:deploy[k] for k in ['id','threshold']},final_ranking=[{k:v for k,v in s.items() if k not in ['logs','probability','selection_indices']} for s in ranked])
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8');pd.DataFrame(family).to_csv(OUT/'family_comparison.csv',index=False)
    print('COMPLETE',json.dumps(result['selection_workflow_mean']),json.dumps(result['deployment']),flush=True)

if __name__=='__main__':main()
