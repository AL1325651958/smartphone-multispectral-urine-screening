"""F1-focused neural model selection with nested, paired outer validation."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse, copy, hashlib, json, pickle, random, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix, precision_score, recall_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from benchmark_deep30 import DeepModel

torch.set_num_threads(1)
ROOT=Path(__file__).parent
OUT=ROOT/'outputs/f1_optimized'
FEATURES=[f'F{i}' for i in range(1,9)]+['IR']
THRESHOLDS=np.arange(.05,.951,.01)

def candidates():
    cfg=[]
    for family in ['MLP','DenseMLP','ResMLP']:
        for prep in ['log','shape']:
            for loss,weight in [('bce',1.),('bce',2.),('focal',1.),('softf1',1.)]:
                cfg.append(dict(id=f'{family}_{prep}_{loss}_w{weight:g}',backend='torch',family=family,prep=prep,loss=loss,weight=weight,width=32,depth=3 if family=='DenseMLP' else 2,dropout=.1))
    for prep in ['raw','log','shape']:
        for alpha in [.1,1.]:
            cfg.append(dict(id=f'MLP_lbfgs_{prep}_a{alpha:g}',backend='sklearn',family='MLP',prep=prep,alpha=alpha,hidden=[16,8]))
    return cfg

def transform(X,prep):
    if prep=='raw':return X
    log=np.log1p(X)
    if prep=='log':return log
    # Label-free spectral shape information; only F1..F8 and IR used.
    level=np.maximum(X[:,:8].mean(1,keepdims=True),1.)
    ratios=X/level
    return np.concatenate([log,ratios],1)

class InputAdapter(nn.Module):
    def __init__(self,cfg,n_inputs):
        super().__init__()
        self.adapter=nn.Identity() if n_inputs==9 else nn.Linear(n_inputs,9)
        self.network=DeepModel(cfg)
    def forward(self,x):return self.network(self.adapter(x))

def metric(y,p,pred=None):
    if pred is None:pred=p>=.5
    cm=confusion_matrix(y,pred,labels=[0,1]);tn,fp,fn,tp=cm.ravel()
    return dict(F1=float(f1_score(y,pred,zero_division=0)),AUC=float(roc_auc_score(y,p)),precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred)),accuracy=float(accuracy_score(y,pred)),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),confusion_matrix=cm.tolist())

def threshold(y,p):
    ys=np.asarray(y).astype(bool);pred=p[:,None]>=THRESHOLDS
    tp=(pred&ys[:,None]).sum(0);fp=(pred&~ys[:,None]).sum(0);fn=(~pred&ys[:,None]).sum(0)
    f=2*tp/np.maximum(2*tp+fp+fn,1)
    best=np.flatnonzero(f>=f.max()-1e-12)
    # Tie-break toward 0.5, fixed in advance.
    index=best[np.argmin(np.abs(THRESHOLDS[best]-.5))]
    return float(THRESHOLDS[index]),float(f[index])

def predict(saved,X):
    features=saved['scaler'].transform(transform(X,saved['config']['prep']))
    if saved['config']['backend']=='sklearn':return saved['model'].predict_proba(features)[:,1]
    model=InputAdapter(saved['config'],features.shape[1]);model.load_state_dict(saved['state']);model.eval()
    with torch.no_grad():return torch.sigmoid(model(torch.tensor(features,dtype=torch.float32))).numpy()

def fit(cfg,X,y,indices,seed,epochs=None):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    transformed=transform(X,cfg['prep']);info=dict(train_indices=indices.tolist(),seed=seed)
    if cfg['backend']=='sklearn':
        scaler=StandardScaler().fit(transformed[indices]);model=MLPClassifier(hidden_layer_sizes=tuple(cfg['hidden']),activation='tanh',solver='lbfgs',alpha=cfg['alpha'],max_iter=6000,max_fun=100000,random_state=seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',ConvergenceWarning);model.fit(scaler.transform(transformed[indices]),y[indices])
        info.update(convergence_warnings=sum(issubclass(w.category,ConvergenceWarning) for w in caught),iterations=int(model.n_iter_))
        return dict(config=cfg,scaler=scaler,model=model,training=info)
    if epochs is None:
        train,stop=train_test_split(indices,test_size=.2,stratify=y[indices],random_state=seed)
    else:train=indices;stop=np.array([],dtype=int)
    scaler=StandardScaler().fit(transformed[train]);xt=torch.tensor(scaler.transform(transformed[train]),dtype=torch.float32);yt=torch.tensor(y[train],dtype=torch.float32)
    if len(stop):xs=torch.tensor(scaler.transform(transformed[stop]),dtype=torch.float32);ys=torch.tensor(y[stop],dtype=torch.float32)
    model=InputAdapter(cfg,xt.shape[1]);optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.005)
    best=float('inf');state=None;wait=0;best_epoch=0
    for ep in range(1,(epochs or 250)+1):
        model.train();optimizer.zero_grad();logits=model(xt)
        if cfg['loss']=='bce':loss=nn.functional.binary_cross_entropy_with_logits(logits,yt,pos_weight=torch.tensor(cfg['weight']))
        elif cfg['loss']=='focal':
            bce=nn.functional.binary_cross_entropy_with_logits(logits,yt,reduction='none');pt=torch.exp(-bce);loss=((1-pt)**2*bce).mean()
        else:
            p=torch.sigmoid(logits);soft=1-(2*(p*yt).sum()+1)/(p.sum()+yt.sum()+1)
            loss=.5*nn.functional.binary_cross_entropy_with_logits(logits,yt)+.5*soft
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite optimization loss')
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
        if epochs is not None:continue
        model.eval()
        with torch.no_grad():vl=float(nn.functional.binary_cross_entropy_with_logits(model(xs),ys))
        if vl<best-1e-5:best=vl;state=copy.deepcopy(model.state_dict());best_epoch=ep;wait=0
        else:wait+=1
        if ep>=40 and wait>=35:break
    if epochs is None:model.load_state_dict(state)
    else:best_epoch=epochs
    info.update(fit_indices=train.tolist(),early_stop_indices=stop.tolist(),best_epoch=best_epoch,stopped_epoch=ep)
    return dict(config=cfg,scaler=scaler,state=model.state_dict(),training=info)

def cached_fit(path,*args,**kwargs):
    if path.exists():
        with path.open('rb') as f:return pickle.load(f)
    saved=fit(*args,**kwargs)
    with path.open('wb') as f:pickle.dump(saved,f)
    return saved

def selection(X,y,indices,cfgs,prefix):
    inner=list(StratifiedKFold(3,shuffle=True,random_state=123).split(X[indices],y[indices]))
    scores=[]
    for cfg in cfgs:
        path=OUT/'cache'/f'{prefix}_{cfg["id"]}_selection.json'
        if path.exists():s=json.loads(path.read_text())
        else:
            p=np.full(len(indices),np.nan);logs=[]
            for j,(tr,va) in enumerate(inner,1):
                train=indices[tr];val=indices[va]
                saved=cached_fit(OUT/'cache'/f'{prefix}_{cfg["id"]}_inner{j}.pkl',cfg,X,y,train,123+j)
                p[va]=predict(saved,X[val]);logs.append(dict(validation_indices=val.tolist(),**saved['training']))
            t,f1=threshold(y[indices],p)
            epochs=int(np.median([l.get('best_epoch',100) for l in logs]))
            s=dict(config=cfg,threshold=t,inner_F1=f1,inner_AUC=float(roc_auc_score(y[indices],p)),epochs=epochs,selection_indices=indices.tolist(),probability=p.tolist(),logs=logs)
            path.write_text(json.dumps(s,indent=2),encoding='utf-8')
        scores.append(s)
    return sorted(scores,key=lambda s:(s['inner_F1'],s['inner_AUC']),reverse=True)

def main():
    OUT.mkdir(exist_ok=True,parents=True);(OUT/'cache').mkdir(exist_ok=True)
    source=ROOT/'data.xlsx';df=pd.read_excel(source);X=df[FEATURES].to_numpy(float);y=(df.MA.to_numpy()>300).astype(int)
    assert np.isfinite(X).all() and (X>=0).all()
    cfgs=candidates();signature=hashlib.sha256(source.read_bytes()).hexdigest()
    manifest=dict(source_sha256=signature,features=FEATURES,candidates=cfgs,outer_seed=17,inner_seed=123,threshold_grid=THRESHOLDS.tolist(),protocol='nested5x3; inner F1 selection; two refit seeds 42/2026; fold-specific threshold selected only from inner OOF')
    if (OUT/'manifest.json').exists():assert json.loads((OUT/'manifest.json').read_text())==manifest,'Output manifest mismatch'
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    splits=list(StratifiedKFold(5,shuffle=True,random_state=17).split(X,y));allp={c['id']:np.zeros(len(y)) for c in cfgs};allpred={c['id']:np.zeros(len(y),dtype=int) for c in cfgs}
    selectedp=np.zeros(len(y));selectedpred=np.zeros(len(y),dtype=int);folds=[];start=time.time()
    for fold,(train,test) in enumerate(splits,1):
        rank=selection(X,y,train,cfgs,f'outer{fold}');chosen=rank[0];foldrows=[]
        for s in rank:
            cfg=s['config'];probs=[]
            for seed in [42,2026]:
                saved=cached_fit(OUT/'cache'/f'outer{fold}_{cfg["id"]}_refit{seed}.pkl',cfg,X,y,train,seed+fold,epochs=s['epochs'])
                probs.append(predict(saved,X[test]))
            avg=np.mean(probs,axis=0);pred=avg>=s['threshold'];allp[cfg['id']][test]=avg;allpred[cfg['id']][test]=pred
            foldrows.append(dict(id=cfg['id'],threshold=s['threshold'],inner_F1=s['inner_F1'],epochs=s['epochs'],**metric(y[test],avg,pred)))
            if cfg['id']==chosen['config']['id']:selectedp[test]=avg;selectedpred[test]=pred
        folds.append(dict(fold=fold,train_indices=train.tolist(),test_indices=test.tolist(),selected=chosen['config']['id'],threshold=chosen['threshold'],inner_F1=chosen['inner_F1'],candidates=foldrows))
        print(f'Fold {fold}/5 selected={chosen["config"]["id"]} threshold={chosen["threshold"]:.2f}, accumulated_F1={f1_score(y[np.concatenate([np.asarray(f["test_indices"]) for f in folds])],selectedpred[np.concatenate([np.asarray(f["test_indices"]) for f in folds])]):.4f} elapsed={time.time()-start:.1f}s',flush=True)
    rows=[dict(id=c['id'],**metric(y,allp[c['id']],allpred[c['id']])) for c in cfgs];rows=sorted(rows,key=lambda r:(r['F1'],r['AUC']),reverse=True)
    result=dict(manifest=manifest,selection_workflow=metric(y,selectedp,selectedpred),candidate_comparison=rows,folds=folds,selected_probability=selectedp.tolist(),selected_prediction=selectedpred.tolist())
    # Final training: repeat internal cross-validation on all data to select deployment config/threshold.
    finalrank=selection(X,y,np.arange(len(y)),cfgs,'final');top=finalrank[0];parts=[]
    for seed in [42,2026]:parts.append(cached_fit(OUT/'cache'/f'final_{top["config"]["id"]}_refit{seed}.pkl',top['config'],X,y,np.arange(len(y)),seed,epochs=top['epochs']))
    with (OUT/'optimized_model.pkl').open('wb') as stream:pickle.dump(dict(parts=parts,threshold=top['threshold'],feature_names=FEATURES,config=top['config']),stream)
    result['deployment']=dict(config=top['config'],threshold=top['threshold'],epochs=top['epochs'],inner_F1=top['inner_F1'])
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    pd.DataFrame(rows).drop(columns='confusion_matrix').to_csv(OUT/'candidate_comparison.csv',index=False)
    table=pd.DataFrame(dict(excel_row=np.arange(len(y))+2,id=df.iloc[:,0],label=y,selected_probability=selectedp,selected_prediction=selectedpred))
    for c in cfgs:table[c['id']+'_probability']=allp[c['id']];table[c['id']+'_prediction']=allpred[c['id']]
    table.to_csv(OUT/'oof_predictions.csv',index=False)
    print('COMPLETE',json.dumps(result['selection_workflow']), 'DEPLOY',json.dumps(result['deployment']),flush=True)

if __name__=='__main__':main()
