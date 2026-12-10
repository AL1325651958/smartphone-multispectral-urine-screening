"""Focused F1 exploration: weighted/soft-label trees, local kernels, bagging and stable thresholds."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,pickle,time,hashlib,warnings
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
import test_preprocessing as p
from catboost import CatBoostClassifier
from xgboost import XGBClassifier
from optimize_f1 import FEATURES,metric,threshold
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/f1_frontier'
warnings.filterwarnings('ignore',category=ConvergenceWarning)

def configurations():
    cs=[]
    def add(kind,mode,**kw):
        id=kind+'_'+mode+'_'+'_'.join(f'{k}{v}' for k,v in kw.items())
        cs.append(dict(id=id,kind=kind,mode=mode,params=kw))
    for mode in ['raw','shape','clr_level']:
        for depth in [6,9]:
            for weight in [1.,2.]:add('Cat',mode,depth=depth,weight=weight)
    for leaves in [16,32]:
        for weight in [1.,2.]:add('Lossguide','raw',leaves=leaves,weight=weight)
    for mode in ['raw','shape']:
        for temperature in [.6,1.2]:add('SoftMA',mode,temperature=temperature)
    for mode in ['raw','shape']:
        for weight in [1.,3.]:add('XGB',mode,weight=weight)
    for mode in ['log','shape','clr_level']:
        for c in [2.,8.]:add('SVM',mode,C=c,weight=2.)
    for mode in ['log','shape']:
        for gamma in [.5,2.]:add('LocalSVM',mode,gamma=gamma)
    for mode in ['log','clr_level']:add('MLP',mode,weight=2.)
    for mode in ['raw','shape']:add('BagCat',mode,weight=1.)
    assert len(cs)==38 and len({c['id'] for c in cs})==38
    return cs

def features(X,mode):
    if mode=='raw':return X
    if mode=='log':return np.log1p(X)
    if mode=='shape':return p.old.features(X,'shape')
    if mode=='clr_level':return p.row_features(X,'clr05_level')
    raise ValueError(mode)

def local_kernel(train,query,gamma,k=10):
    # Self-tuning Gaussian affinity; training radii exclude each training point itself.
    dt=cdist(train,train,'sqeuclidean');rtrain=np.sqrt(np.partition(dt,k,axis=1)[:,k])
    dq=cdist(query,train,'sqeuclidean')
    same=query is train
    rquery=rtrain if same else np.sqrt(np.partition(dq,k-1,axis=1)[:,k-1])
    kernel=np.exp(-gamma*dq/np.maximum(rquery[:,None]*rtrain[None,:],1e-8))
    return kernel,rtrain,rquery

def fit(c,X,y,ma,tr,seed,path):
    if path.exists():
        with path.open('rb') as f:s=pickle.load(f)
        assert s['config']==c and s['train_indices']==tr.tolist() and s['seed']==seed;return s
    scaler=StandardScaler().fit(features(X,c['mode'])[tr]);z=scaler.transform(features(X,c['mode'])[tr]);q=c['params'];kind=c['kind'];models=[]
    train_radii=None;stored_z=None;sampleweight=np.where(y[tr]==1,q.get('weight',1.),1.)
    for offset in ([0,101,202] if kind=='BagCat' else [0]):
        rs=seed+offset;target=y[tr];v=z
        if kind in ['Cat','SoftMA','BagCat','Lossguide']:
            args=dict(iterations=400,depth=q.get('depth',7),learning_rate=.035,l2_leaf_reg=5.,random_seed=rs,thread_count=1,verbose=False,allow_writing_files=False)
            if kind=='SoftMA':args['loss_function']='CrossEntropy';target=expit((np.log1p(ma[tr])-np.log(301.))/q['temperature'])
            if kind=='Lossguide':args.update(grow_policy='Lossguide',max_leaves=q['leaves'],depth=10,min_data_in_leaf=10)
            model=CatBoostClassifier(**args);model.fit(v,target,sample_weight=sampleweight)
        elif kind=='XGB':
            model=XGBClassifier(n_estimators=400,max_depth=3,learning_rate=.035,reg_lambda=10.,min_child_weight=8,subsample=.85,colsample_bytree=.9,tree_method='hist',n_jobs=1,random_state=rs,eval_metric='logloss');model.fit(v,target,sample_weight=sampleweight)
        elif kind=='SVM':
            model=SVC(C=q['C'],gamma='scale',class_weight={0:1.,1:q['weight']},probability=True,random_state=rs);model.fit(v,target)
        elif kind=='LocalSVM':
            stored_z=z;v,train_radii,_=local_kernel(z,z,q['gamma']);model=SVC(C=2.,kernel='precomputed',probability=True,random_state=rs);model.fit(v,target)
        elif kind=='MLP':
            model=MLPClassifier(hidden_layer_sizes=(32,16),activation='tanh',solver='lbfgs',alpha=3.,max_iter=1500,max_fun=25000,random_state=rs);model.fit(v,target,sample_weight=sampleweight)
        else:raise ValueError(kind)
        models.append(model)
    s=dict(config=c,scaler=scaler,models=models,train_indices=tr.tolist(),seed=seed,train_features=stored_z,train_radii=train_radii,mlp_iterations=int(models[0].n_iter_) if kind=='MLP' else None)
    with path.open('wb') as f:pickle.dump(s,f,pickle.HIGHEST_PROTOCOL)
    return s

def predict(s,X):
    z=s['scaler'].transform(features(X,s['config']['mode']))
    if s['config']['kind']=='LocalSVM':
        q=s['config']['params'];d=cdist(z,s['train_features'],'sqeuclidean');r=np.sqrt(np.partition(d,9,axis=1)[:,9]);z=np.exp(-q['gamma']*d/np.maximum(r[:,None]*s['train_radii'][None,:],1e-8))
    return np.mean([m.predict_proba(z)[:,1] for m in s['models']],0)

def inner(c,X,y,ma,tr,prefix):
    path=OUT/'cache'/f'{prefix}_{c["id"]}_selection.json'
    if path.exists():
        s=json.loads(path.read_text(encoding='utf-8'));assert s['selection_indices']==tr.tolist();return s
    probs=np.zeros(len(tr))
    for j,(it,iv) in enumerate(StratifiedKFold(5,shuffle=True,random_state=123).split(X[tr],y[tr]),1):
        s=fit(c,X,y,ma,tr[it],42+j,OUT/'cache'/f'{prefix}_{c["id"]}_inner{j}.pkl');probs[iv]=predict(s,X[tr[iv]])
    t,f=threshold(y[tr],probs);s=dict(id=c['id'],members=[c['id']],weights=[1.],operation='mean',config=c,probability=probs.tolist(),selection_indices=tr.tolist(),threshold=t,inner_F1=f,inner_AUC=metric(y[tr],probs,probs>=t)['AUC'])
    path.write_text(json.dumps(s,indent=2),encoding='utf-8');return s

def references(X,y,tr,prefix):
    prior=p.previous(X,y,tr,prefix);prior=dict(prior,operation='mean')
    scores=[]
    for c in p.configs():
        s=json.loads((p.OUT/'cache'/f'{prefix}_{c["id"]}_selection.json').read_text(encoding='utf-8'));assert s['selection_indices']==tr.tolist();scores.append(s)
    shared=next(s for s in p.rank(prior,scores,y[tr]) if s['id']=='BlendProportions_0.5')
    return prior,dict(shared,id='Reference50',members=['Reference50'],weights=[1.],operation='mean',reference_choice=shared['members'][1],selection_indices=tr.tolist())

def combine(ps,weights,operation):
    a=np.stack(ps)
    if operation=='mean':return np.sum(np.array(weights)[:,None]*a,0)
    if operation=='logit':return expit(np.sum(np.array(weights)[:,None]*logit(np.clip(a,1e-5,1-1e-5)),0))
    raise ValueError(operation)

def stable_threshold(y,probability,seed=62026):
    rng=np.random.default_rng(seed);groups=[np.flatnonzero(y==v) for v in [0,1]];ts=[]
    for _ in range(160):
        ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]);ts.append(threshold(y[ix],probability[ix])[0])
    return float(np.median(ts))

def rank(refs,scores,y):
    rows=list(refs)+list(scores)
    best=max(scores,key=lambda s:(s['inner_F1'],s['inner_AUC']))
    rows.append(dict(best,id='BestNew'))
    def group(c):
        kind=c['kind'];return 'Trees' if kind in ['Cat','Lossguide','SoftMA','BagCat','XGB'] else ('Kernel' if kind in ['SVM','LocalSVM'] else 'MLP')
    diverse=[]
    for label in ['Trees','Kernel','MLP']:
        ss=[s for s in scores if group(s['config'])==label];top=max(ss,key=lambda s:(s['inner_F1'],s['inner_AUC']));auc=max(ss,key=lambda s:(s['inner_AUC'],s['inner_F1']))
        rows += [dict(top,id='Best'+label),dict(auc,id='AUC'+label)]
        diverse.append(auc)
    def add(id,members,weights,operation='mean'):
        prob=combine([np.asarray(s['probability']) for s in members],weights,operation);t,f=threshold(y,prob)
        s=dict(id=id,members=[m['id'] for m in members],weights=weights,operation=operation,probability=prob.tolist(),threshold=t,inner_F1=f,inner_AUC=metric(y,prob,prob>=t)['AUC']);rows.append(s);return s
    # These ensemble rules and weights are frozen before inspecting current outer results.
    for label,base in [('Prev',refs[0]),('Ref50',refs[1])]:
        for w in [.25,.5,.75]:add(f'Blend{label}Best_{w}',[base,best],[1-w,w])
        add('Blend'+label+'Diverse',[base]+diverse,[.5,1/6,1/6,1/6])
        add('Logit'+label+'Diverse',[base]+diverse,[.5,1/6,1/6,1/6],'logit')
    add('DiverseAUC',diverse,[1/3]*3)
    add('LogitDiverseAUC',diverse,[1/3]*3,'logit')
    for base in refs:
        prob=np.array(base['probability']);t=stable_threshold(y,prob);rows.append(dict(base,id=base['id']+'_StableThreshold',threshold=t,inner_F1=metric(y,prob,prob>=t)['F1']))
    return sorted(rows,key=lambda s:(s['inner_F1'],s['inner_AUC']),reverse=True)

def flattened(choice,ranked):
    lookup={s['id']:s for s in ranked};weights={}
    def walk(id,w):
        if id in ['PreviousWorkflow','Reference50'] or id in {c['id'] for c in configurations()}:weights[id]=weights.get(id,0)+w;return
        row=lookup[id]
        assert row['operation']=='mean'
        for m,q in zip(row['members'],row['weights']):walk(m,w*q)
    # Top-level logit operation remains top-level, using direct base members only.
    if choice['operation']=='logit':return choice['members'],choice['weights'],'logit'
    for m,w in zip(choice['members'],choice['weights']):walk(m,w)
    return list(weights),list(weights.values()),'mean'

def deploy(choice,ranked,X,y,ma,tr,reference,path):
    members,weights,operation=flattened(choice,ranked);parts=[];lookup={c['id']:c for c in configurations()}
    for id in members:
        if id=='PreviousWorkflow':
            with (p.old.OUT/'error_improved_model.pkl').open('rb') as f:s=pickle.load(f)
            parts.append(dict(kind='previous',saved=s))
        elif id=='Reference50':
            c=next(c for c in p.configs() if c['id']==reference['reference_choice'])
            with (p.old.OUT/'error_improved_model.pkl').open('rb') as f:baseline=pickle.load(f)
            fitted=p.fit(c,X,y,tr,42,p.OUT/'cache'/f'final_{c["id"]}.pkl')
            parts.append(dict(kind='reference50',saved=dict(feature_names=FEATURES,id='Reference50',threshold=reference['threshold'],parts=[dict(kind='previous',saved=baseline),dict(kind='preprocessing',saved=fitted)],weights=[.5,.5])))
        else:parts.append(dict(kind='new',saved=fit(lookup[id],X,y,ma,tr,42,OUT/'cache'/f'final_{id}.pkl')))
    saved=dict(id=choice['id'],feature_names=FEATURES,threshold=choice['threshold'],members=members,weights=weights,operation=operation,parts=parts)
    with path.open('wb') as f:pickle.dump(saved,f,pickle.HIGHEST_PROTOCOL)
    return dict(id=saved['id'],members=members,weights=weights,operation=operation,threshold=saved['threshold'],model=path.name)

def main():
    OUT.mkdir(exist_ok=True,parents=True);(OUT/'cache').mkdir(exist_ok=True);df=pd.read_excel(ROOT/'data.xlsx');X=df[FEATURES].to_numpy(float);ma=df.MA.to_numpy(float);y=(ma>300).astype(int);cs=configurations()
    manifest=dict(source_sha256=hashlib.sha256((ROOT/'data.xlsx').read_bytes()).hexdigest(),configs=cs,outer_seeds=[17,29],inner_seed=123,inner_folds=5,threshold_grid=[.05,.95,.01],protocol='All parameters/model/threshold choices use training rows only; prior datasets reused across exploration; not independent validation',reference50='Prespecified this round after previous exploration; not new independent proof')
    mp=OUT/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text(encoding='utf-8'))==manifest
    mp.write_text(json.dumps(manifest,indent=2),encoding='utf-8');prior=json.loads((p.old.OUT/'results.json').read_text(encoding='utf-8'));pre=json.loads((p.OUT/'results.json').read_text(encoding='utf-8'));repeats=[];folds=[];start=time.time()
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=6) as pool:
        for rep,seed in enumerate([17,29],1):
            allp={};allpred={};pp=np.zeros(len(y));pr=np.zeros(len(y),int);preart=np.load(p.OUT/f'candidate_oof_repeat{rep}.npz')
            for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y),1):
                prefix=f'rep{rep}_outer{fold}';refs=references(X,y,tr,prefix)
                expect=next(f for f in prior['folds'] if f['repeat']==rep and f['fold']==fold);assert refs[0]['baseline_choice']==expect['selected'] and refs[0]['threshold']==expect['threshold'] and expect['train_indices']==tr.tolist() and expect['test_indices']==te.tolist()
                print('START',prefix,flush=True);scores=list(pool.map(lambda c:inner(c,X,y,ma,tr,prefix),cs));ranked=rank(refs,scores,y[tr]);top=ranked[0]
                values={'PreviousWorkflow':np.array(prior['repeats'][rep-1]['selected_probability'])[te],'Reference50':preart['BlendProportions_0.5'][0,te]}
                def outer(c):return predict(fit(c,X,y,ma,tr,42+fold,OUT/'cache'/f'{prefix}_{c["id"]}_outer.pkl'),X[te])
                values.update(zip([c['id'] for c in cs],pool.map(outer,cs)))
                for s in ranked:
                    ids,ws,op=flattened(s,ranked);prob=combine([values[id] for id in ids],ws,op)
                    allp.setdefault(s['id'],np.zeros(len(y)))[te]=prob;allpred.setdefault(s['id'],np.zeros(len(y),int))[te]=prob>=s['threshold']
                pp[te]=allp[top['id']][te];pr[te]=allpred[top['id']][te]
                row=dict(repeat=rep,fold=fold,train_indices=tr.tolist(),test_indices=te.tolist(),selected=top['id'],threshold=top['threshold'],inner_F1=top['inner_F1'],members=top['members'],weights=top['weights'],operation=top['operation'],**metric(y[te],pp[te],pr[te]));folds.append(row)
                (OUT/f'{prefix}.json').write_text(json.dumps(row,indent=2),encoding='utf-8');print(prefix,top['id'],'F1',round(row['F1'],4),'FP',row['FP'],'FN',row['FN'],'seconds',round(time.time()-start,1),flush=True)
            assert np.array_equal(allpred['PreviousWorkflow'],prior['repeats'][rep-1]['selected_prediction']) and np.allclose(allp['Reference50'],preart['BlendProportions_0.5'][0]) and np.array_equal(allpred['Reference50'],preart['BlendProportions_0.5'][1])
            repeats.append(dict(repeat=rep,selection_workflow=metric(y,pp,pr),selected_probability=pp.tolist(),selected_prediction=pr.tolist(),candidate_comparison=[dict(id=id,**metric(y,allp[id],allpred[id])) for id in allp]))
            np.savez_compressed(OUT/f'candidate_oof_repeat{rep}.npz',**{id:np.stack([allp[id],allpred[id]]) for id in allp});print('REPEAT',rep,json.dumps(repeats[-1]['selection_workflow']),flush=True)
        tr=np.arange(len(y));refs=references(X,y,tr,'final');scores=list(pool.map(lambda c:inner(c,X,y,ma,tr,'final'),cs));ranked=rank(refs,scores,y);top=ranked[0]
        deployment=deploy(top,ranked,X,y,ma,tr,refs[1],OUT/'f1_frontier_model.pkl')
        # Reference50 is a frozen candidate from the preceding round, saved separately for transparent comparison.
        refdeploy=deploy(refs[1],ranked,X,y,ma,tr,refs[1],OUT/'reference50_model.pkl')
    r=dict(manifest=manifest,repeats=repeats,folds=folds,selection_mean={k:float(np.mean([v['selection_workflow'][k] for v in repeats])) for k in ['F1','AUC','precision','recall','accuracy','FP','FN']},deployment=deployment,reference50_deployment=refdeploy,final_ranking=[{k:v for k,v in s.items() if k not in ['probability','selection_indices']} for s in ranked])
    (OUT/'results.json').write_text(json.dumps(r,indent=2),encoding='utf-8');print('COMPLETE',json.dumps(r['selection_mean']),json.dumps(deployment),flush=True)

if __name__=='__main__':main()
