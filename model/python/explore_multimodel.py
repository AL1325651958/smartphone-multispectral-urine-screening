"""Repeated nested model exploration; MA>300 labels, F1-selected inner thresholds."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse, hashlib, json, pickle, time, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,HistGradientBoostingClassifier,GradientBoostingClassifier,AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis,QuadraticDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from lightgbm import LGBMClassifier
from threadpoolctl import threadpool_limits
from optimize_f1 import FEATURES,transform,threshold,metric

ROOT=Path(__file__).parent
OUT=ROOT/'outputs/multimodel_v1'
OUTER_SEEDS=[17,29]
VOTES=[('Vote_MLP_SVM_RF',['MLP','SVM','RF']),('Vote_SVM_ET_LGBM',['SVM','ExtraTrees','LightGBM']),('Vote_MLP_ET_HGB',['MLP','ExtraTrees','HistGB']),('Vote_FiveFamilies',['MLP','SVM','Logistic','RF','LightGBM'])]

def configurations():
    cs=[]
    def add(family,prep='raw',**params):
        if family=='MLP' and params['hidden']==[16,8]:id=f'MLP_lbfgs_{prep}_a{params["alpha"]:g}'
        else:id=f'{family}_{prep}_'+ '_'.join(f'{k}{v}' for k,v in params.items()).replace(' ','').replace('[','').replace(']','').replace(',','x')
        cs.append(dict(id=id,family=family,prep=prep,params=params))
    for prep in ['raw','log','shape']:
        for alpha in [.1,1.]:add('MLP',prep,hidden=[16,8],alpha=alpha)
    for prep in ['raw','log']:
        for hidden in [[8,4],[32,16]]:
            for alpha in [1.,5.]:add('MLP',prep,hidden=hidden,alpha=alpha)
    for prep in ['raw','log','shape']:
        for c in [.5,2.,10.]:add('SVM',prep,C=c)
        for c in [.1,1.]:add('Logistic',prep,C=c)
    for family in ['RF','ExtraTrees']:
        for depth in [4,8,None]:
            for leaf in [3,8]:add(family,depth=depth,leaf=leaf)
    for leaves in [7,15]:
        for reg in [1.,5.]:add('HistGB',leaves=leaves,reg=reg)
        for leaf in [10,25]:add('LightGBM',leaves=leaves,leaf=leaf)
    for n in [80,160]:
        for depth in [1,2]:add('GradientBoost',n=n,depth=depth)
    for depth in [1,2]:add('AdaBoost',depth=depth)
    for prep in ['log','shape']:
        for k in [9,21,41]:add('KNN',prep,k=k)
    for prep in ['raw','log']:
        add('LDA',prep);add('GaussianNB',prep)
    for prep in ['log','shape']:
        for reg in [.1,.5]:add('QDA',prep,reg=reg)
    assert len({c['id'] for c in cs})==len(cs)
    return cs

def estimator(c,seed):
    f=c['family'];p=c['params']
    if f=='MLP':return MLPClassifier(hidden_layer_sizes=tuple(p['hidden']),activation='tanh',solver='lbfgs',alpha=p['alpha'],max_iter=6000,max_fun=100000,random_state=seed)
    if f=='SVM':return SVC(C=p['C'],kernel='rbf',gamma='scale',probability=True,random_state=seed)
    if f=='Logistic':return LogisticRegression(C=p['C'],max_iter=2000,random_state=seed)
    if f in ['RF','ExtraTrees']:
        cls=RandomForestClassifier if f=='RF' else ExtraTreesClassifier
        return cls(n_estimators=180,max_depth=p['depth'],min_samples_leaf=p['leaf'],max_features=.8,n_jobs=1,random_state=seed)
    if f=='HistGB':return HistGradientBoostingClassifier(max_iter=150,learning_rate=.04,max_leaf_nodes=p['leaves'],min_samples_leaf=15,l2_regularization=p['reg'],early_stopping=False,random_state=seed)
    if f=='LightGBM':return LGBMClassifier(n_estimators=180,learning_rate=.04,num_leaves=p['leaves'],min_child_samples=p['leaf'],reg_lambda=3.,colsample_bytree=.9,n_jobs=1,verbosity=-1,random_state=seed)
    if f=='GradientBoost':return GradientBoostingClassifier(n_estimators=p['n'],learning_rate=.04,max_depth=p['depth'],min_samples_leaf=8,random_state=seed)
    if f=='AdaBoost':return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=p['depth'],min_samples_leaf=8,random_state=seed),n_estimators=150,learning_rate=.05,random_state=seed)
    if f=='KNN':return KNeighborsClassifier(n_neighbors=p['k'],weights='distance',n_jobs=1)
    if f=='LDA':return LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')
    if f=='QDA':return QuadraticDiscriminantAnalysis(reg_param=p['reg'])
    if f=='GaussianNB':return GaussianNB(var_smoothing=1e-8)
    raise ValueError(f)

def predict(saved,X):
    features=saved['scaler'].transform(transform(X,saved['config']['prep']))
    # LightGBM was trained on named transformed columns, avoiding spurious feature-name warnings.
    if saved['config']['family']=='LightGBM':features=pd.DataFrame(features,columns=saved['model'].feature_name_)
    return saved['model'].predict_proba(features)[:,1]

def seedlist(c,fold):return [42+fold,2026+fold] if c['family']=='MLP' else [42+fold]

def fit_cached(c,X,y,indices,seed,path,reuse=None):
    if path.exists():
        with path.open('rb') as f:saved=pickle.load(f)
        assert saved['training']['train_indices']==indices.tolist() and saved['training']['seed']==seed and saved['config']==c
        return saved
    if reuse is not None and reuse.exists():
        with reuse.open('rb') as f:saved=pickle.load(f)
        assert saved['training']['train_indices']==indices.tolist() and saved['training']['seed']==seed
        assert saved['config']['prep']==c['prep'] and saved['model'].alpha==c['params']['alpha'] and list(saved['model'].hidden_layer_sizes)==c['params']['hidden']
        saved['config']=c;saved['reused_from']=str(reuse.relative_to(ROOT))
    else:
        scaler=StandardScaler().fit(transform(X,c['prep'])[indices]);model=estimator(c,seed);features=scaler.transform(transform(X,c['prep'])[indices])
        if c['family']=='LightGBM':features=pd.DataFrame(features,columns=[f'x{i}' for i in range(features.shape[1])])
        # Warning capture is used in a sequential inner fit per worker. sklearn convergence flags are also read from fitted models.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');model.fit(features,y[indices])
        saved=dict(config=c,scaler=scaler,model=model,training=dict(train_indices=indices.tolist(),seed=seed,warnings=[str(w.message) for w in caught],iterations=int(getattr(model,'n_iter_',0)) if np.isscalar(getattr(model,'n_iter_',0)) else np.asarray(model.n_iter_).tolist()))
    with path.open('wb') as f:pickle.dump(saved,f)
    return saved

def inner_candidate(c,X,y,tr,prefix,outer_seed,outer_fold):
    path=OUT/'cache'/f'{prefix}_{c["id"]}_selection.json'
    if path.exists():
        s=json.loads(path.read_text());assert s['selection_indices']==tr.tolist();return s
    p=np.zeros(len(tr));logs=[]
    for j,(it,iv) in enumerate(StratifiedKFold(5,shuffle=True,random_state=123).split(X[tr],y[tr]),1):
        probs=[]
        for seed in seedlist(c,j):
            reuse=None
            if outer_seed==17 and c['family']=='MLP' and c['params']['hidden']==[16,8]:
                oldprefix=f'outer{outer_fold}' if outer_fold!='final' else 'final'
                reuse=ROOT/'outputs/f1_ensemble/cache'/f'{oldprefix}_{c["id"]}_inner{j}_seed{seed-j}.pkl'
            fit=fit_cached(c,X,y,tr[it],seed,OUT/'cache'/f'{prefix}_{c["id"]}_inner{j}_seed{seed}.pkl',reuse)
            probs.append(predict(fit,X[tr[iv]]));logs.append(dict(inner_fold=j,validation_indices=tr[iv].tolist(),**fit['training']))
        p[iv]=np.mean(probs,0)
    t,f1=threshold(y[tr],p)
    s=dict(id=c['id'],family=c['family'],config=c,members=[c['id']],threshold=t,inner_F1=f1,inner_AUC=metric(y[tr],p,p>=t)['AUC'],selection_indices=tr.tolist(),probability=p.tolist(),logs=logs)
    path.write_text(json.dumps(s,indent=2),encoding='utf-8');return s

def rank_candidates(scores,ytr):
    scores=list(scores)
    for id,families in VOTES:
        members=[max((s for s in scores if s['family']==f),key=lambda s:(s['inner_F1'],s['inner_AUC'])) for f in families]
        p=np.mean([m['probability'] for m in members],0);t,f1=threshold(ytr,p)
        scores.append(dict(id=id,family='SoftVote',config=None,members=[m['id'] for m in members],threshold=t,inner_F1=f1,inner_AUC=metric(ytr,p,p>=t)['AUC'],probability=p.tolist()))
    return sorted(scores,key=lambda s:(s['inner_F1'],s['inner_AUC']),reverse=True)

def outer_base(c,X,y,tr,te,prefix,outer_seed,fold):
    probs=[];paths=[]
    for seed in seedlist(c,fold):
        reuse=None
        if outer_seed==17 and c['family']=='MLP' and c['params']['hidden']==[16,8]:reuse=ROOT/'outputs/f1_optimized/cache'/f'outer{fold}_{c["id"]}_refit{seed-fold}.pkl'
        path=OUT/'cache'/f'{prefix}_{c["id"]}_refit{seed}.pkl';fit=fit_cached(c,X,y,tr,seed,path,reuse)
        probs.append(predict(fit,X[te]));paths.append(str(path.relative_to(OUT)))
    return dict(id=c['id'],probability=np.mean(probs,0).tolist(),paths=paths)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'cache').mkdir(exist_ok=True)
    source=ROOT/'data.xlsx';df=pd.read_excel(source);X=df[FEATURES].to_numpy(float);ma=df.MA.to_numpy(float);y=(ma>300).astype(int)
    assert np.isfinite(X).all() and (X>=0).all() and np.isfinite(ma).all()
    cfg=configurations();ids=[c['id'] for c in cfg]+[v[0] for v in VOTES]
    manifest=dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),features=FEATURES,candidates=cfg,votes=VOTES,outer_seeds=OUTER_SEEDS,inner_seed=123,inner_folds=5,threshold_grid=[.05,.95,.01],protocol='repeated nested5x5; training-only model and threshold selection; two-seed MLP, one-seed other models; exploratory, no independent test')
    manifest=json.loads(json.dumps(manifest));path=OUT/'manifest.json'
    if path.exists():assert json.loads(path.read_text())==manifest
    path.write_text(json.dumps(manifest,indent=2),encoding='utf-8');start=time.time();repeats=[];allrows=[];folds=[]
    print(f'{len(cfg)} base configs + {len(VOTES)} voting workflows; {len(set(c["family"] for c in cfg))} base families; {args.workers} fit workers',flush=True)
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=args.workers) as pool:
        for rep,outer_seed in enumerate(OUTER_SEEDS,1):
            pp=np.zeros(len(y));pr=np.zeros(len(y),int);allp={id:np.zeros(len(y)) for id in ids};allpred={id:np.zeros(len(y),int) for id in ids};rep_folds=[]
            for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=outer_seed).split(X,y),1):
                prefix=f'rep{rep}_outer{fold}';print(f'Start {prefix} inner fits',flush=True)
                scores=list(pool.map(lambda c:inner_candidate(c,X,y,tr,prefix,outer_seed,fold),cfg));rank=rank_candidates(scores,y[tr]);chosen=rank[0]
                print(f'{prefix} inner selection {chosen["id"]} F1={chosen["inner_F1"]:.4f}; outer refits',flush=True)
                base=list(pool.map(lambda c:outer_base(c,X,y,tr,te,prefix,outer_seed,fold),cfg));lookup={v['id']:v for v in base};foldrows=[]
                for s in rank:
                    p=np.mean([lookup[id]['probability'] for id in s['members']],0);pred=p>=s['threshold'];allp[s['id']][te]=p;allpred[s['id']][te]=pred
                    foldrows.append(dict(id=s['id'],family=s['family'],members=s['members'],threshold=s['threshold'],inner_F1=s['inner_F1'],inner_AUC=s['inner_AUC'],**metric(y[te],p,pred)))
                    if s['id']==chosen['id']:pp[te]=p;pr[te]=pred
                record=dict(repeat=rep,outer_seed=outer_seed,fold=fold,train_indices=tr.tolist(),test_indices=te.tolist(),selected=chosen['id'],members=chosen['members'],threshold=chosen['threshold'],inner_F1=chosen['inner_F1'],candidates=foldrows,base_models=base,**metric(y[te],pp[te],pr[te]))
                folds.append(record);rep_folds.append(record)
                (OUT/f'{prefix}.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
                print(f'{prefix} F1={record["F1"]:.4f} recall={record["recall"]:.2f} elapsed={time.time()-start:.1f}s',flush=True)
            comparison=[dict(id=id,family=next(s['family'] for s in rank if s['id']==id),**metric(y,allp[id],allpred[id])) for id in ids]
            comparison.sort(key=lambda s:(s['F1'],s['AUC']),reverse=True)
            repeats.append(dict(repeat=rep,outer_seed=outer_seed,selection_workflow=metric(y,pp,pr),candidate_comparison=comparison,selected_probability=pp.tolist(),selected_prediction=pr.tolist()))
            table=pd.DataFrame(dict(repeat=rep,excel_row=np.arange(len(y))+2,id=df.iloc[:,0],MA=ma,label=y,selected_probability=pp,selected_prediction=pr))
            for f in rep_folds:
                ix=f['test_indices'];table.loc[ix,'fold']=f['fold'];table.loc[ix,'threshold']=f['threshold'];table.loc[ix,'selected_model']=f['selected']
            for id in ids:table[id+'_probability']=allp[id];table[id+'_prediction']=allpred[id]
            table.to_csv(OUT/f'oof_repeat{rep}.csv',index=False);allrows.append(table.iloc[:,:11])
            print('REPEAT COMPLETE',rep,json.dumps(repeats[-1]['selection_workflow']),flush=True)
        print('Final all-data inner selection',flush=True)
        all_indices=np.arange(len(y));scores=list(pool.map(lambda c:inner_candidate(c,X,y,all_indices,'final',17,'final'),cfg));finalrank=rank_candidates(scores,y);top=finalrank[0]
        members=[]
        for id in top['members']:
            c=next(c for c in cfg if c['id']==id);parts=[]
            for seed in seedlist(c,0):parts.append(fit_cached(c,X,y,all_indices,seed,OUT/'cache'/f'final_{id}_refit{seed}.pkl'))
            members.append(dict(id=id,parts=parts))
        deploy=dict(feature_names=FEATURES,id=top['id'],threshold=top['threshold'],members=members)
        with (OUT/'multimodel_model.pkl').open('wb') as f:pickle.dump(deploy,f)
    averaged=[]
    for id in ids:
        rs=[next(c for c in rp['candidate_comparison'] if c['id']==id) for rp in repeats]
        row=dict(id=id,family=rs[0]['family'])
        for key in ['F1','AUC','precision','recall','accuracy']:row[key+'_mean']=float(np.mean([v[key] for v in rs]));row[key+'_sd']=float(np.std([v[key] for v in rs],ddof=1))
        row['F1_repeat1']=rs[0]['F1'];row['F1_repeat2']=rs[1]['F1'];averaged.append(row)
    averaged.sort(key=lambda c:(c['F1_mean'],c['AUC_mean']),reverse=True)
    aggregate={k+'_mean':float(np.mean([p['selection_workflow'][k] for p in repeats])) for k in ['F1','AUC','precision','recall','accuracy']}
    result=dict(manifest=manifest,repeats=repeats,folds=folds,candidate_comparison=averaged,selection_workflow_repeated=aggregate,deployment=dict(id=top['id'],members=top['members'],threshold=top['threshold'],inner_F1=top['inner_F1'],inner_AUC=top['inner_AUC']),final_selection=[{k:v for k,v in s.items() if k not in ['logs','probability','selection_indices']} for s in finalrank])
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8');pd.DataFrame(averaged).to_csv(OUT/'candidate_comparison.csv',index=False);pd.concat(allrows,ignore_index=True).to_csv(OUT/'selected_oof_predictions.csv',index=False)
    print('COMPLETE',json.dumps(aggregate),'DEPLOY',json.dumps(result['deployment']),flush=True)

if __name__=='__main__':main()
