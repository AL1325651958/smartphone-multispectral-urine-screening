"""AS7341 row proportions and preprocessing, matched repeated nested validation."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import json,pickle,time,hashlib,warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler,RobustScaler,QuantileTransformer,PowerTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
import improve_errors as old
from catboost import CatBoostClassifier
from optimize_f1 import FEATURES,metric,threshold
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs/preprocessing'
MODES=['share9','share9_level','share8','share8_level','clr05','clr05_level','clr1','snv','snv_level','msc','l2','logdiff','robust','quantile','power','pca']

def configs():
    rows=[dict(id=f'{kind}_{mode}',kind=kind,mode=mode) for mode in MODES for kind in ['cat','svm']]
    rows += [dict(id=f'mlp_{mode}',kind='mlp',mode=mode) for mode in ['share9_level','clr05_level','snv_level','quantile']]
    return rows

def row_features(X,mode,reference=None):
    X=np.asarray(X,float);total=X.sum(1,keepdims=True);visible=X[:,:8].sum(1,keepdims=True)
    level=np.log1p(total);safe=np.maximum(total,1e-12)
    if mode.startswith('share9'):v=X/safe
    elif mode.startswith('share8'):v=X/np.maximum(visible,1e-12)
    elif mode.startswith('clr'):
        z=np.log(X+(.5 if mode.startswith('clr05') else 1.));v=z-z.mean(1,keepdims=True)
    elif mode.startswith('snv'):
        v=(X-X.mean(1,keepdims=True))/np.maximum(X.std(1,keepdims=True),1e-12)
        if mode.endswith('_level'):return np.c_[v,level,np.log1p(X.std(1))]
    elif mode=='l2':v=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-12)
    elif mode=='msc':
        assert reference is not None
        centered=reference-reference.mean();den=float(centered@centered)
        slope=(X-X.mean(1,keepdims=True))@centered/max(den,1e-12)
        slope=np.where(np.abs(slope)<1e-8,1.,slope)
        intercept=X.mean(1)-slope*reference.mean();v=(X-intercept[:,None])/slope[:,None]
    elif mode=='logdiff':
        z=np.log1p(X);v=np.c_[z,np.diff(z[:,:8],axis=1),np.diff(z[:,:8],n=2,axis=1)]
    elif mode in ['robust','quantile','pca']:v=np.log1p(X)
    elif mode=='power':v=X
    else:raise ValueError(mode)
    return np.c_[v,level] if mode.endswith('_level') else v

def fit_transform(X,tr,mode,seed):
    reference=X[tr].mean(0) if mode=='msc' else None
    v=row_features(X,mode,reference)
    if mode=='robust':scaler=RobustScaler()
    elif mode=='quantile':scaler=QuantileTransformer(n_quantiles=min(100,len(tr)),output_distribution='normal',random_state=seed)
    elif mode=='power':scaler=PowerTransformer(method='yeo-johnson',standardize=True)
    else:scaler=StandardScaler()
    scaler.fit(v[tr]);v=scaler.transform(v);pca=None
    if mode=='pca':pca=PCA(n_components=7,whiten=True).fit(v[tr]);v=pca.transform(v)
    return dict(reference=reference,scaler=scaler,pca=pca),v

def transformed(saved,X):
    v=saved['scaler'].transform(row_features(X,saved['config']['mode'],saved['reference']))
    return saved['pca'].transform(v) if saved['pca'] is not None else v

def fit(c,X,y,tr,seed,path):
    if path.exists():
        with path.open('rb') as f:s=pickle.load(f)
        assert s['config']==c and s['train_indices']==tr.tolist() and s['seed']==seed
        return s
    s,v=fit_transform(X,tr,c['mode'],seed)
    if c['kind']=='cat':model=CatBoostClassifier(iterations=220,depth=5,learning_rate=.04,l2_leaf_reg=5.,random_seed=seed,thread_count=1,verbose=False,allow_writing_files=False)
    elif c['kind']=='svm':model=SVC(C=2.,gamma='scale',probability=True,random_state=seed)
    else:model=MLPClassifier(hidden_layer_sizes=(32,16),activation='tanh',solver='lbfgs',alpha=1.,max_iter=800,random_state=seed)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always',ConvergenceWarning);model.fit(v[tr],y[tr])
    s.update(config=c,model=model,train_indices=tr.tolist(),seed=seed,warnings=[str(w.message) for w in captured])
    with path.open('wb') as f:pickle.dump(s,f,pickle.HIGHEST_PROTOCOL)
    return s

def predict(saved,X):return saved['model'].predict_proba(transformed(saved,X))[:,1]

def inner(c,X,y,tr,prefix):
    path=OUT/'cache'/f'{prefix}_{c["id"]}_selection.json'
    if path.exists():
        s=json.loads(path.read_text(encoding='utf-8'));assert s['selection_indices']==tr.tolist();return s
    p=np.zeros(len(tr))
    for j,(it,iv) in enumerate(StratifiedKFold(5,shuffle=True,random_state=123).split(X[tr],y[tr]),1):
        s=fit(c,X,y,tr[it],42+j,OUT/'cache'/f'{prefix}_{c["id"]}_inner{j}.pkl');p[iv]=predict(s,X[tr[iv]])
    t,f1=threshold(y[tr],p)
    s=dict(id=c['id'],members=[c['id']],weights=[1.],config=c,threshold=t,inner_F1=f1,inner_AUC=metric(y[tr],p,p>=t)['AUC'],probability=p.tolist(),selection_indices=tr.tolist())
    path.write_text(json.dumps(s,indent=2),encoding='utf-8');return s

def previous(X,y,tr,prefix):
    b=old.baseline_scores(X,y,tr,prefix,17,'final')[0]
    base=dict(b,id='PreviousWorkflow',baseline_choice=b['id'])
    ss=[]
    for c in old.configurations():
        s=json.loads((old.OUT/'cache'/f'{prefix}_{c["id"]}_selection.json').read_text(encoding='utf-8'))
        assert s['selection_indices']==tr.tolist();ss.append(s)
    top=old.rank([base]+ss,y[tr])[0]
    return dict(top,id='PreviousWorkflow',members=['PreviousWorkflow'],weights=[1.],baseline_choice=top['id'])

def rank(base,scores,y):
    rows=[base]+list(scores)
    best=max(scores,key=lambda s:(s['inner_F1'],s['inner_AUC']))
    proportions=[s for s in scores if s['config']['mode'].startswith(('share','clr'))]
    bestshare=max(proportions,key=lambda s:(s['inner_F1'],s['inner_AUC']))
    rows += [dict(best,id='BestPreprocessing'),dict(bestshare,id='BestProportions')]
    for label,new in [('Prep',best),('Proportions',bestshare)]:
        for w in [.25,.5,.75]:
            p=(1-w)*np.array(base['probability'])+w*np.array(new['probability']);t,f=threshold(y,p)
            rows.append(dict(id=f'Blend{label}_{w}',members=['PreviousWorkflow',new['id']],weights=[1-w,w],threshold=t,inner_F1=f,inner_AUC=metric(y,p,p>=t)['AUC'],probability=p.tolist()))
    return sorted(rows,key=lambda s:(s['inner_F1'],s['inner_AUC']),reverse=True)

def deploy(top,lookup,X,y,tr,path):
    parts=[]
    for id in top['members']:
        if id=='PreviousWorkflow':
            with (old.OUT/'error_improved_model.pkl').open('rb') as f:saved=pickle.load(f)
            parts.append(dict(kind='previous',saved=saved))
        else:parts.append(dict(kind='preprocessing',saved=fit(lookup[id],X,y,tr,42,OUT/'cache'/f'final_{id}.pkl')))
    saved=dict(id=top['id'],feature_names=FEATURES,threshold=top['threshold'],weights=top['weights'],parts=parts)
    with path.open('wb') as f:pickle.dump(saved,f,pickle.HIGHEST_PROTOCOL)
    return dict(id=top['id'],threshold=top['threshold'],weights=top['weights'],members=top['members'],model=path.name)

def main():
    OUT.mkdir(exist_ok=True,parents=True);(OUT/'cache').mkdir(exist_ok=True)
    df=pd.read_excel(ROOT/'data.xlsx');X=df[FEATURES].to_numpy(float);y=(df.MA>300).to_numpy(int)
    cs=configs();lookup={c['id']:c for c in cs};prior=json.loads((old.OUT/'results.json').read_text(encoding='utf-8'))
    manifest=dict(source_sha256=hashlib.sha256((ROOT/'data.xlsx').read_bytes()).hexdigest(),configs=cs,outer_seeds=[17,29],inner_folds=5,inner_seed=123,features=FEATURES,source_context='AS7341; 500 different patients; fixed acquisition; no blank/dark/Clear/batch data',protocol='All fitted preprocessing, model choice, blending and thresholds use outer training rows only; exploratory reused dataset')
    path=OUT/'manifest.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==manifest
    path.write_text(json.dumps(manifest,indent=2),encoding='utf-8');folds=[];repeats=[];start=time.time()
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=3) as pool:
        for rep,seed in enumerate([17,29],1):
            pp=np.zeros(len(y));pr=np.zeros(len(y),int);allp={};allpred={}
            for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y),1):
                prefix=f'rep{rep}_outer{fold}';base=previous(X,y,tr,prefix)
                expected=next(f for f in prior['folds'] if f['repeat']==rep and f['fold']==fold)
                assert base['baseline_choice']==expected['selected'] and base['threshold']==expected['threshold'] and expected['train_indices']==tr.tolist() and expected['test_indices']==te.tolist()
                scores=list(pool.map(lambda c:inner(c,X,y,tr,prefix),cs));ranked=rank(base,scores,y[tr]);top=ranked[0]
                values={'PreviousWorkflow':np.array(prior['repeats'][rep-1]['selected_probability'])[te]}
                def outer(c):return predict(fit(c,X,y,tr,42+fold,OUT/'cache'/f'{prefix}_{c["id"]}_outer.pkl'),X[te])
                values.update(zip([c['id'] for c in cs],pool.map(outer,cs)))
                for s in ranked:
                    p=sum(w*values[id] for w,id in zip(s['weights'],s['members']))
                    allp.setdefault(s['id'],np.zeros(len(y)))[te]=p;allpred.setdefault(s['id'],np.zeros(len(y),int))[te]=p>=s['threshold']
                pp[te]=allp[top['id']][te];pr[te]=allpred[top['id']][te]
                row=dict(repeat=rep,fold=fold,selected=top['id'],members=top['members'],weights=top['weights'],threshold=top['threshold'],inner_F1=top['inner_F1'],baseline_choice=base['baseline_choice'],train_indices=tr.tolist(),test_indices=te.tolist(),**metric(y[te],pp[te],pr[te]));folds.append(row)
                (OUT/f'{prefix}.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
                print(prefix,top['id'],'F1',round(row['F1'],4),'FP',row['FP'],'FN',row['FN'],'seconds',round(time.time()-start,1),flush=True)
            assert np.array_equal(allpred['PreviousWorkflow'],prior['repeats'][rep-1]['selected_prediction'])
            repeats.append(dict(repeat=rep,selection_workflow=metric(y,pp,pr),selected_probability=pp.tolist(),selected_prediction=pr.tolist(),candidate_comparison=[dict(id=id,**metric(y,allp[id],allpred[id])) for id in allp]))
            np.savez_compressed(OUT/f'candidate_oof_repeat{rep}.npz',**{id:np.stack([allp[id],allpred[id]]) for id in allp})
            print('REPEAT',rep,json.dumps(repeats[-1]['selection_workflow']),flush=True)
        tr=np.arange(len(y));base=previous(X,y,tr,'final');scores=list(pool.map(lambda c:inner(c,X,y,tr,'final'),cs));ranked=rank(base,scores,y);top=ranked[0]
        assert base['baseline_choice']==prior['deployment']['id']
        deployment=deploy(top,lookup,X,y,tr,OUT/'preprocessing_model.pkl')
        share=next(s for s in ranked if s['id']=='BestProportions');sharedeploy=deploy(share,lookup,X,y,tr,OUT/'proportions_model.pkl')
    results=dict(manifest=manifest,repeats=repeats,folds=folds,selection_mean={k:float(np.mean([r['selection_workflow'][k] for r in repeats])) for k in ['F1','AUC','precision','recall','accuracy','FP','FN']},deployment=deployment,proportions_deployment=sharedeploy,final_ranking=[{k:v for k,v in s.items() if k not in ['probability','selection_indices']} for s in ranked])
    (OUT/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8');print('COMPLETE',json.dumps(results['selection_mean']),json.dumps(deployment),flush=True)

if __name__=='__main__':main()
