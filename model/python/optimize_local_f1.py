"""Focused local-kernel search and training-only F1 blending / regularized stacking."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,pickle,hashlib,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import explore_f1_frontier as b
import combine_f1_frontier as combined
from optimize_f1 import threshold,metric,THRESHOLDS
ROOT=b.ROOT;OUT=ROOT/'outputs/f1_local_v2'

def configs():
    cs=[]
    def add(mode='log',kernel='local',**q):
        params=dict(k=10,gamma=2.,C=2.,weight=1.)
        params.update(q);cs.append(dict(id=kernel+'_'+mode+'_'+'_'.join(f'{k}{v}' for k,v in params.items()),mode=mode,kernel=kernel,params=params))
    for k in [5,10,20,40]:
        for gamma in [1.,2.,4.]:
            for c in [.5,2.,8.]:add(k=k,gamma=gamma,C=c)
    for weight in [1.5,2.,3.]:
        for c in [2.,8.]:add(C=c,weight=weight)
    for mode in ['dropF1','dropIR','visible','reduced','clrlevel','sharelevel','pca_white','pca_plain']:
        for gamma in [1.,2.,4.]:add(mode=mode,gamma=gamma)
    for kernel in ['multiscale','anchor_rbf']:
        for gamma in [1.,2.,4.]:
            for c in [2.,8.]:add(kernel=kernel,gamma=gamma,C=c)
    for mode in ['log','reduced']:
        for exponent in [.5,1.5]:add(mode=mode,kernel='distance_weight',exponent=exponent)
    assert len(cs)==82 and len({c['id'] for c in cs})==82;return cs

def feature(X,mode):
    if mode.startswith('diff_'):
        from channel_difference_features import features as difference_features
        return difference_features(X,mode)
    z=np.log1p(X)
    if mode in ['log','pca_white','pca_plain']:return z
    if mode=='dropF1':return z[:,1:]
    if mode in ['dropIR','visible']:return z[:,:8] if mode=='dropIR' else np.c_[z[:,:8],np.log1p(X[:,:8].sum(1))]
    if mode=='reduced':return z[:,[1,2,3,4,6,7,8]]
    if mode=='clrlevel':return b.p.row_features(X,'clr05_level')
    if mode=='sharelevel':return b.p.row_features(X,'share9_level')
    raise ValueError(mode)

def adapt(X,tr,mode):
    scaler=StandardScaler().fit(feature(X,mode)[tr]);z=scaler.transform(feature(X,mode)[tr]);pca=None
    if mode.startswith('pca_'):
        pca=PCA(n_components=7,whiten=mode=='pca_white').fit(z);z=pca.transform(z)
    return scaler,pca,z

def kernel_train(z,c):
    q=c['params'];d=cdist(z,z,'sqeuclidean');ks=[5,10,20,40] if c['kernel']=='multiscale' else [q['k']]
    radii=np.stack([np.sqrt(np.partition(d,k,axis=1)[:,k]) for k in ks],1)
    base=np.mean([np.exp(-q['gamma']*d/np.maximum(radii[:,i,None]*radii[None,:,i],1e-8)) for i in range(len(ks))],0)
    # Explicit anchor features provide a positive-semidefinite Gaussian kernel alternative.
    anchor=None
    if c['kernel']=='anchor_rbf':
        anchor=base;base=np.exp(-cdist(anchor,anchor,'sqeuclidean')/z.shape[0])
    return base,radii,ks,anchor

def fit(c,X,y,tr,seed,path):
    if path.exists():
        with path.open('rb') as f:s=pickle.load(f)
        assert s['config']==c and s['train_indices']==tr.tolist() and s['seed']==seed;return s
    scaler,pca,z=adapt(X,tr,c['mode']);kernel,radii,ks,anchor=kernel_train(z,c)
    q=c['params'];weights=np.ones(len(tr))
    if c['kernel']=='distance_weight':
        # Weight isolated versus dense observations using features only, never opposite-class labels.
        weights=np.clip((radii[:,0]/np.median(radii[:,0]))**q['exponent'],.25,4.)
    model=SVC(C=q['C'],kernel='precomputed',class_weight={0:1.,1:q['weight']},probability=True,random_state=seed).fit(kernel,y[tr],sample_weight=weights)
    s=dict(config=c,scaler=scaler,pca=pca,train_features=z,radii=radii,ks=ks,anchor=anchor,model=model,train_indices=tr.tolist(),seed=seed,sample_weights=weights)
    with path.open('wb') as f:pickle.dump(s,f,pickle.HIGHEST_PROTOCOL)
    return s

def predict(s,X):
    z=s['scaler'].transform(feature(X,s['config']['mode']))
    if s['pca'] is not None:z=s['pca'].transform(z)
    d=cdist(z,s['train_features'],'sqeuclidean');q=s['config']['params'];r=np.stack([np.sqrt(np.partition(d,k-1,axis=1)[:,k-1]) for k in s['ks']],1)
    kernel=np.mean([np.exp(-q['gamma']*d/np.maximum(r[:,i,None]*s['radii'][None,:,i],1e-8)) for i in range(len(s['ks']))],0)
    if s['anchor'] is not None:kernel=np.exp(-cdist(kernel,s['anchor'],'sqeuclidean')/len(s['train_indices']))
    return s['model'].predict_proba(kernel)[:,1]

def inner(c,X,y,tr,prefix):
    path=OUT/'cache'/f'{prefix}_{c["id"]}_selection.json'
    if path.exists():
        s=json.loads(path.read_text(encoding='utf-8'));assert s['selection_indices']==tr.tolist();return s
    prob=np.zeros(len(tr))
    for j,(it,iv) in enumerate(StratifiedKFold(5,shuffle=True,random_state=123).split(X[tr],y[tr]),1):
        prob[iv]=predict(fit(c,X,y,tr[it],42+j,OUT/'cache'/f'{prefix}_{c["id"]}_inner{j}.pkl'),X[tr[iv]])
    t,f=threshold(y[tr],prob);s=dict(id=c['id'],members=[c['id']],weights=[1.],operation='mean',config=c,selection_indices=tr.tolist(),probability=prob.tolist(),threshold=t,inner_F1=f,inner_AUC=metric(y[tr],prob,prob>=t)['AUC'])
    path.write_text(json.dumps(s,indent=2),encoding='utf-8');return s

def refs(X,y,tr,prefix):
    rows,_=combined.ranking(X,y,tr,prefix)
    mapping=[('PreviousWorkflow','PreviousWorkflow'),('LocalSVM_log_gamma2.0','LocalReference'),('BlendRef50Diverse','DiverseReference'),('AUCSelection','AUCReference')]
    return [dict(next(s for s in rows if s['id']==orig),id=id,members=[id],weights=[1.],operation='mean') for orig,id in mapping]

def blend_search(P,y):
    rng=np.random.default_rng(20261012)
    # Candidate weights are fixed pseudo-random draws, followed by deterministic local refinement.
    ws=np.r_[np.eye(P.shape[1]),np.full((1,P.shape[1]),1/P.shape[1]),rng.dirichlet(np.ones(P.shape[1])*.8,480)]
    def score(weights):
        probs=weights@P.T;f=[];ts=[]
        for prob in probs:
            t,v=threshold(y,prob);ts.append(t);f.append(v)
        i=max(range(len(f)),key=lambda i:(f[i],-np.sum((weights[i]-1/P.shape[1])**2)))
        return weights[i],ts[i],f[i]
    best,t,f=score(ws)
    for step in [.10,.05,.02]:
        trials=[best]
        for i in range(len(best)):
            for j in range(len(best)):
                if i!=j and best[j]>=step:
                    w=best.copy();w[i]+=step;w[j]-=step;trials.append(w)
        new,nt,nf=score(np.array(trials))
        if nf>f+1e-12:best,t,f=new,nt,nf
    return best,t,f

def ranking(reference,scores,y):
    rows=list(reference)+list(scores)
    best=max(scores,key=lambda s:(s['inner_F1'],s['inner_AUC']));auc=max(scores,key=lambda s:(s['inner_AUC'],s['inner_F1']))
    rows += [dict(best,id='BestLocal'),dict(auc,id='AUCLocal')]
    def add(id,members,weights,op='mean',extra=None):
        P=np.stack([s['probability'] for s in members],1)
        if op=='stack':prob=extra['meta_oof']
        else:prob=P@np.array(weights)
        t,f=threshold(y,prob);row=dict(id=id,members=[s['id'] for s in members],weights=list(weights),operation=op,probability=prob.tolist(),threshold=t,inner_F1=f,inner_AUC=metric(y,prob,prob>=t)['AUC'])
        if extra is not None:row.update({k:v for k,v in extra.items() if k!='meta_oof'})
        rows.append(row);return row
    topf=sorted(scores,key=lambda s:(s['inner_F1'],s['inner_AUC']),reverse=True)[:5]
    topa=sorted(scores,key=lambda s:(s['inner_AUC'],s['inner_F1']),reverse=True)[:5]
    avf=add('LocalTop5F1',topf,[.2]*5);ava=add('LocalTop5AUC',topa,[.2]*5)
    for base in reference:
        for w in [.25,.5,.75]:add('Blend'+base['id']+'_'+str(w),[base,best],[1-w,w])
    blendmembers=reference+[best,ava];P=np.stack([s['probability'] for s in blendmembers],1);weights,_,_=blend_search(P,y)
    add('F1WeightBlend',blendmembers,weights)
    add('UniformReferenceLocal',blendmembers,[1/len(blendmembers)]*len(blendmembers))
    # Meta-model validation uses held-out rows of training OOF predictions; outer fold remains entirely unseen.
    for C in [.05,.5,5.]:
        for balanced in [False,True]:
            prob=np.zeros(len(y));meta_train=[]
            for it,iv in StratifiedKFold(5,shuffle=True,random_state=731).split(P,y):
                scaler=StandardScaler().fit(P[it]);model=LogisticRegression(C=C,max_iter=1500,class_weight='balanced' if balanced else None).fit(scaler.transform(P[it]),y[it]);prob[iv]=model.predict_proba(scaler.transform(P[iv]))[:,1]
                meta_train.append(dict(train_positions=it.tolist(),valid_positions=iv.tolist()))
            add(f'Stack_C{C}_balanced{balanced}',blendmembers,[],op='stack',extra=dict(meta_C=C,meta_balanced=balanced,meta_oof=prob,meta_splits=meta_train))
    chosen=max(rows,key=lambda s:(s['inner_F1'],s['inner_AUC']));byauc=max(rows,key=lambda s:(s['inner_AUC'],s['inner_F1']))
    rows += [dict(chosen,id='SelectionF1',choice=chosen['id']),dict(byauc,id='SelectionAUC',choice=byauc['id'])]
    return rows

def outer_probability(row,lookup,values,ytr=None):
    if row['id'] in values:return values[row['id']]
    P=np.stack([values[id] if id in values else outer_probability(lookup[id],lookup,values,ytr) for id in row['members']],1)
    if row['operation']=='stack':
        trainP=np.stack([lookup[id]['probability'] for id in row['members']],1);scaler=StandardScaler().fit(trainP)
        model=LogisticRegression(C=row['meta_C'],max_iter=1500,class_weight='balanced' if row['meta_balanced'] else None).fit(scaler.transform(trainP),ytr)
        return model.predict_proba(scaler.transform(P))[:,1]
    return P@np.array(row['weights'])

def reference_parts():
    import pickle
    paths={'PreviousWorkflow':b.p.old.OUT/'error_improved_model.pkl','LocalReference':combined.OUT/'candidate_local_svm_model.pkl','DiverseReference':combined.OUT/'candidate_diverse_model.pkl','AUCReference':combined.OUT/'auc_selection_model.pkl'}
    saved={}
    for id,path in paths.items():
        with path.open('rb') as f:saved[id]=dict(kind='previous' if id=='PreviousWorkflow' else 'frontier',saved=pickle.load(f))
    return saved

def deploy(row,rows,X,y,tr,path):
    lookup={s['id']:s for s in rows};refparts=reference_parts();configs_byid={c['id']:c for c in configs()}
    def part(id):
        if id in refparts:return refparts[id]
        if id in configs_byid:return dict(kind='local',saved=fit(configs_byid[id],X,y,tr,42,OUT/'cache'/f'final_{id}.pkl'))
        return dict(kind='nested',saved=node(lookup[id]))
    def node(row):
        saved=dict(id=row['id'],threshold=row['threshold'],operation=row['operation'],weights=row['weights'],feature_names=b.FEATURES,parts=[part(id) for id in row['members']],members=row['members'])
        if row['operation']=='stack':
            P=np.stack([lookup[id]['probability'] for id in row['members']],1);scaler=StandardScaler().fit(P);model=LogisticRegression(C=row['meta_C'],max_iter=1500,class_weight='balanced' if row['meta_balanced'] else None).fit(scaler.transform(P),y);saved.update(meta_scaler=scaler,meta_model=model)
        return saved
    saved=node(row)
    with path.open('wb') as f:pickle.dump(saved,f,pickle.HIGHEST_PROTOCOL)
    return dict(id=row['id'],choice=row.get('choice',row['id']),threshold=row['threshold'],operation=row['operation'],members=row['members'],weights=row['weights'],model=path.name)

def main():
    OUT.mkdir(exist_ok=True,parents=True);(OUT/'cache').mkdir(exist_ok=True);df=pd.read_excel(ROOT/'data.xlsx');X=df[b.FEATURES].to_numpy(float);y=(df.MA>300).to_numpy(int);cs=configs();old=json.loads((combined.OUT/'results.json').read_text(encoding='utf-8'))
    manifest=dict(source_sha256=hashlib.sha256((ROOT/'data.xlsx').read_bytes()).hexdigest(),configs=cs,outer_seeds=[17,29],inner_seed=123,inner_folds=5,features=b.FEATURES,protocol='Same nested folds, training-only preprocessing and selection; meta-models fit training OOF predictions; exploratory reused data')
    mp=OUT/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text(encoding='utf-8'))==manifest
    mp.write_text(json.dumps(manifest,indent=2),encoding='utf-8');folds=[];repeats=[];start=time.time()
    with threadpool_limits(limits=1),ThreadPoolExecutor(max_workers=6) as pool:
        for rep,seed in enumerate([17,29],1):
            art=np.load(combined.OUT/f'candidate_oof_repeat{rep}.npz');allp={};allpred={};pp=np.zeros(len(y));pr=np.zeros(len(y),int)
            for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y),1):
                prefix=f'rep{rep}_outer{fold}';reference=refs(X,y,tr,prefix);scores=list(pool.map(lambda c:inner(c,X,y,tr,prefix),cs));rows=ranking(reference,scores,y[tr]);lookup={s['id']:s for s in rows};top=lookup['SelectionF1']
                values=dict(PreviousWorkflow=art['PreviousWorkflow'][0,te],LocalReference=art['LocalSVM_log_gamma2.0'][0,te],DiverseReference=art['BlendRef50Diverse'][0,te],AUCReference=art['AUCSelection'][0,te])
                def outer(c):return predict(fit(c,X,y,tr,42+fold,OUT/'cache'/f'{prefix}_{c["id"]}_outer.pkl'),X[te])
                values.update(zip([c['id'] for c in cs],pool.map(outer,cs)))
                for s in rows:
                    prob=outer_probability(s,lookup,values,y[tr]);allp.setdefault(s['id'],np.zeros(len(y)))[te]=prob;allpred.setdefault(s['id'],np.zeros(len(y),int))[te]=prob>=s['threshold']
                pp[te]=allp[top['id']][te];pr[te]=allpred[top['id']][te]
                row=dict(repeat=rep,fold=fold,train_indices=tr.tolist(),test_indices=te.tolist(),selected=top['choice'],threshold=top['threshold'],inner_F1=top['inner_F1'],**metric(y[te],pp[te],pr[te]));folds.append(row)
                (OUT/f'{prefix}.json').write_text(json.dumps(row,indent=2),encoding='utf-8');print(prefix,top['choice'],'F1',round(row['F1'],4),'FP',row['FP'],'FN',row['FN'],'seconds',round(time.time()-start,1),flush=True)
            repeats.append(dict(repeat=rep,selection_workflow=metric(y,pp,pr),selected_probability=pp.tolist(),selected_prediction=pr.tolist(),candidate_comparison=[dict(id=id,**metric(y,allp[id],allpred[id])) for id in allp]));np.savez_compressed(OUT/f'candidate_oof_repeat{rep}.npz',**{id:np.stack([allp[id],allpred[id]]) for id in allp});print('REPEAT',rep,json.dumps(repeats[-1]['selection_workflow']),flush=True)
        tr=np.arange(len(y));reference=refs(X,y,tr,'final');scores=list(pool.map(lambda c:inner(c,X,y,tr,'final'),cs));rows=ranking(reference,scores,y);lookup={s['id']:s for s in rows}
        deployments={}
        for id,name in [('SelectionF1','local_f1_model.pkl'),('SelectionAUC','local_auc_model.pkl'),('F1WeightBlend','learned_blend_model.pkl')]:deployments[id]=deploy(lookup[id],rows,X,y,tr,OUT/name)
    r=dict(manifest=manifest,repeats=repeats,folds=folds,selection_mean={k:float(np.mean([rp['selection_workflow'][k] for rp in repeats])) for k in ['F1','AUC','precision','recall','accuracy','FP','FN']},deployments=deployments,final_ranking=sorted([{k:v for k,v in s.items() if k not in ['probability','selection_indices','meta_splits']} for s in rows],key=lambda s:(s['inner_F1'],s['inner_AUC']),reverse=True))
    (OUT/'results.json').write_text(json.dumps(r,indent=2),encoding='utf-8');print('COMPLETE',json.dumps(r['selection_mean']),json.dumps(deployments),flush=True)

if __name__=='__main__':main()
