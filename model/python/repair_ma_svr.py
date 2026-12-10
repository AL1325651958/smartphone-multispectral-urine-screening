"""Robust MA auxiliary SVR versus matched SVC, train-inner blending and thresholds."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,pickle,hashlib,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC,SVR
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
from optimize_f1 import FEATURES,metric,threshold,THRESHOLDS
from explore_f5_centered import feats
from explore_modern_neural import reference

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/ma_svr_repair';REF=ROOT/'outputs/f1_local_v2/refined'
WEIGHTS=[.1,.25,.5]

def configs():
    return [dict(id=f'{target}_{mode}_g{gamma:g}_C{C:g}',target=target,mode=mode,gamma=gamma,C=C)
            for target in ['logMA','cappedMA','binary'] for mode in ['log','share'] for gamma in [.03,.1,.3] for C in [2.,8.]]

def target_values(ma,target):
    v=np.log1p(ma)-np.log(301.)
    return np.clip(v,-2.,2.) if target=='cappedMA' else v

def transform(s,X):
    z=s['scaler'].transform(feats(X,s['config']['mode']))
    if s['config']['mode']=='share':z[:,9:]*=.1
    return z

def fit(c,X,y,ma,tr,seed,path):
    if path.exists():
        with path.open('rb') as f:s=pickle.load(f)
        assert s['config']==c and s['train_indices']==tr.tolist() and s['seed']==seed
        return s
    sc=StandardScaler().fit(feats(X,c['mode'])[tr]);s=dict(config=c,scaler=sc,train_indices=tr.tolist(),seed=seed)
    z=transform(s,X[tr]);weights=np.where(y[tr]==1,2.,1.)
    if c['target']=='binary':m=SVC(C=c['C'],gamma=c['gamma'],probability=True,random_state=seed).fit(z,y[tr],sample_weight=weights)
    else:m=SVR(C=c['C'],gamma=c['gamma'],epsilon=.1).fit(z,target_values(ma[tr],c['target']),sample_weight=weights)
    s.update(model=m,target_sha256=hashlib.sha256(np.ascontiguousarray(y[tr] if c['target']=='binary' else target_values(ma[tr],c['target'])).tobytes()).hexdigest())
    with path.open('wb') as f:pickle.dump(s,f,pickle.HIGHEST_PROTOCOL)
    return s

def predict(s,X):
    z=transform(s,X)
    return s['model'].predict_proba(z)[:,1] if s['config']['target']=='binary' else expit(s['model'].predict(z))

def worker(args):
    c,X,y,ma,tr,te,prefix,fold=args;path=OUT/'cache'/f'{prefix}_{c["id"]}_selection.json'
    with threadpool_limits(limits=1):
        if path.exists():s=json.loads(path.read_text());assert s['config']==c and s['selection_indices']==tr.tolist()
        else:
            p=np.zeros(len(tr))
            for j,(it,iv) in enumerate(StratifiedKFold(5,shuffle=True,random_state=123).split(X[tr],y[tr]),1):
                p[iv]=predict(fit(c,X,y,ma,tr[it],1100+j,OUT/'cache'/f'{prefix}_{c["id"]}_inner{j}.pkl'),X[tr[iv]])
            t,f=threshold(y[tr],p);s=dict(id=c['id'],config=c,selection_indices=tr.tolist(),probability=p.tolist(),threshold=t,inner_F1=f,inner_AUC=metric(y[tr],p,p>=t)['AUC']);path.write_text(json.dumps(s,indent=2))
        q=predict(fit(c,X,y,ma,tr,1100+fold,OUT/'cache'/f'{prefix}_{c["id"]}_outer.pkl'),X[te]) if len(te) else None
        return s,q

def constrained_threshold(y,p,minimum=.75):
    pred=p[:,None]>=THRESHOLDS;yy=y[:,None].astype(bool);tp=(pred&yy).sum(0);fp=(pred&~yy).sum(0);fn=(~pred&yy).sum(0);f=2*tp/np.maximum(2*tp+fp+fn,1);recall=tp/max(int(y.sum()),1)
    eligible=np.flatnonzero(recall>=minimum)
    if not len(eligible):return threshold(y,p)[0],False
    best=eligible[f[eligible]>=f[eligible].max()-1e-12];i=best[np.argmin(np.abs(THRESHOLDS[best]-.5))]
    return float(THRESHOLDS[i]),True

def rows_for(scores,y,ref):
    rows=[]
    def add(id,p,candidate,weight):
        t,f=threshold(y,p);ct,met=constrained_threshold(y,p);m=metric(y,p,p>=t);cm=metric(y,p,p>=ct)
        rows.append(dict(id=id,candidate=candidate,weight=weight,probability=p.tolist(),threshold=t,inner_F1=f,inner_AUC=m['AUC'],recall_threshold=ct,recall_eligible=met,recall_inner_F1=cm['F1'],recall_inner_recall=cm['recall']))
    rp=np.asarray(ref['probability']);add('FrozenLocalReference',rp,None,0.)
    for s in scores:
        p=np.asarray(s['probability']);add(s['id'],p,s['id'],1.)
        for w in WEIGHTS:add(f'Blend_{s["id"]}_w{w:g}',(1-w)*rp+w*p,s['id'],w)
    key=lambda v:(v['inner_F1'],v['inner_AUC'],-v['weight'])
    best=max(rows,key=key);regrows=[r for r in rows if r['candidate'] is None or not r['candidate'].startswith('binary')];regbest=max(regrows,key=key)
    recallbest=max(rows,key=lambda v:(v['recall_eligible'],v['recall_inner_F1'],v['inner_AUC'],-v['weight']))
    rows.extend([dict(best,id='RepairF1Selection',choice=best['id']),dict(regbest,id='RegressionOnlySelection',choice=regbest['id']),dict(recallbest,id='RepairRecall75',choice=recallbest['id'],threshold=recallbest['recall_threshold'])])
    return rows

def outer_probability(row,values):
    if row['candidate'] is None:return values['FrozenLocalReference']
    return (1-row['weight'])*values['FrozenLocalReference']+row['weight']*values[row['candidate']]

def infer(s,X):
    from predict_local_f1 import infer as old
    p=old(s['reference'],X)[0] if s['weight']<1. else np.zeros(len(X))
    if s['candidate'] is not None:p=(1-s['weight'])*p+s['weight']*predict(s['candidate'],X)
    return p,(p>=s['threshold']).astype(int)

def deploy(row,X,y,ma,path):
    with (REF/'candidate_blend0707_model.pkl').open('rb') as f:ref=pickle.load(f)
    c=next((c for c in configs() if c['id']==row['candidate']),None);candidate=fit(c,X,y,ma,np.arange(len(y)),1100,OUT/'cache'/f'final_{c["id"]}.pkl') if c is not None else None
    s=dict(id=row['id'],choice=row.get('choice',row['id']),threshold=row['threshold'],weight=row['weight'],candidate=candidate,reference=ref if row['weight']<1. else None,feature_names=FEATURES)
    with path.open('wb') as f:pickle.dump(s,f,pickle.HIGHEST_PROTOCOL)
    return dict(id=s['id'],choice=s['choice'],candidate_id=row['candidate'],weight=s['weight'],threshold=s['threshold'],model=path.name)

def main():
    OUT.mkdir(exist_ok=True);(OUT/'cache').mkdir(exist_ok=True);df=pd.read_excel(ROOT/'data.xlsx');X=df[FEATURES].to_numpy(float);ma=df.MA.to_numpy(float);y=(ma>300).astype(int);cs=configs();manifest=dict(source_sha256=hashlib.sha256((ROOT/'data.xlsx').read_bytes()).hexdigest(),configs=cs,outer_seeds=[17,29],inner_seed=123,weights=WEIGHTS,regression_epsilon=.1,anomaly_sample_weight=2.,share_weight=.1,recall_target=.75,protocol='All transformations/targets fitted on training only; old reference train predictions rebuilt; no test MA input; repeatedly reused development patients')
    mp=OUT/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest
    mp.write_text(json.dumps(manifest,indent=2));folds=[];reps=[];start=time.time()
    with ThreadPoolExecutor(max_workers=4) as pool,threadpool_limits(limits=1):
        for rep,seed in enumerate([17,29],1):
            pfull={};zfull={};old=np.load(REF/f'candidate_oof_repeat{rep}.npz')['Fixed3BlendDiverseReference_0.75']
            for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y),1):
                prefix=f'rep{rep}_outer{fold}';scores=[];values=dict(FrozenLocalReference=old[0,te])
                for s,q in pool.map(worker,[(c,X,y,ma,tr,te,prefix,fold) for c in cs]):scores.append(s);values[s['id']]=q
                ref=reference(X,y,tr,prefix);rows=rows_for(scores,y[tr],ref)
                for row in rows:
                    p=outer_probability(row,values);pfull.setdefault(row['id'],np.zeros(len(y)))[te]=p;zfull.setdefault(row['id'],np.zeros(len(y),int))[te]=p>=row['threshold']
                for id in ['RepairF1Selection','RegressionOnlySelection','RepairRecall75']:
                    row=next(v for v in rows if v['id']==id);folds.append(dict(repeat=rep,fold=fold,workflow=id,choice=row['choice'],candidate=row['candidate'],weight=row['weight'],threshold=row['threshold'],train_indices=tr.tolist(),test_indices=te.tolist(),**metric(y[te],pfull[id][te],zfull[id][te])))
                print(prefix,[(v['workflow'],v['choice'],round(v['F1'],4)) for v in folds[-3:]],'seconds',round(time.time()-start,1),flush=True)
            np.savez_compressed(OUT/f'candidate_oof_repeat{rep}.npz',**{k:np.stack([pfull[k],zfull[k]]) for k in pfull});reps.append(dict(repeat=rep,candidate_comparison=[dict(id=k,**metric(y,pfull[k],zfull[k])) for k in pfull]));print('REPEAT',rep,[(v['id'],v['F1']) for v in reps[-1]['candidate_comparison'][-3:]],flush=True)
        tr=np.arange(len(y));scores=[s for s,_ in pool.map(worker,[(c,X,y,ma,tr,np.array([],int),'final',0) for c in cs])];rows=rows_for(scores,y,reference(X,y,tr,'final'));deployments=[deploy(next(v for v in rows if v['id']==id),X,y,ma,OUT/name) for id,name in [('RepairF1Selection','repair_f1_model.pkl'),('RegressionOnlySelection','regression_selection_model.pkl'),('RepairRecall75','repair_recall75_model.pkl')]]
    r=dict(manifest=manifest,repeats=reps,folds=folds,deployments=deployments,final_rows=[{k:v for k,v in row.items() if k!='probability'} for row in rows]);(OUT/'results.json').write_text(json.dumps(r,indent=2));print('COMPLETE',deployments,flush=True)

if __name__=='__main__':main()
