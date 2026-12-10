"""GPU nested benchmark of deep tabular architectures, without label leakage."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,copy,hashlib,json,pickle,random,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import StratifiedKFold,train_test_split
from sklearn.preprocessing import StandardScaler
from deep_architecture_models import FamilyModel,EXTRA
from optimize_f1 import FEATURES,threshold,metric

ROOT=Path(__file__).parent;OUT=ROOT/'outputs/deep_architectures'
OUTER_SEEDS=[17,29];DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(1)
FAMILIES=['MLP','WideDeep','ResMLP','GatedMLP','DenseMLP','DCN','CNN1D','GRU','LSTM','Transformer',*EXTRA]

def configs():
    cs=[]
    for family in FAMILIES:
        for width,depth in [(32,4),(32,8),(64,4)]:
            if family in ['Highway','GLU','SELU','SIREN','DeepRBF','DeepFM','NFM','AutoInt','BiGRU','BiLSTM','VanillaRNN','TCN','SeparableCNN','DilatedCNN','InceptionCNN','CNNGRU','CNNLSTM','TransformerCLS','AttentionPool','AutoencoderClassifier'] and (width,depth)==(64,4):continue
            cs.append(dict(id=f'{family}_w{width}_d{depth}',family=family,width=width,depth=depth,dropout=.25 if width==64 else .2,prep='log'))
    for family in ['MLP','ResMLP','GatedMLP','Transformer']:
        cs.append(dict(id=f'{family}_w32_d12',family=family,width=32,depth=12,dropout=.25,prep='log'))
    assert len({c['id'] for c in cs})==len(cs)
    return cs

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def feature_matrix(X,c):
    return np.log1p(X) if c['prep']=='log' else X

class Model(nn.Module):
    def __init__(self,c):super().__init__();self.net=FamilyModel({k:c[k] for k in ['family','width','depth','dropout']})
    def forward(self,x):return self.net(x)

def fit(c,X,y,indices,seed,epochs=None,max_epochs=200):
    seed_all(seed)
    if epochs is None:tr,stop=train_test_split(indices,test_size=.2,stratify=y[indices],random_state=seed)
    else:tr,stop=indices,np.array([],dtype=int)
    raw=feature_matrix(X,c);scaler=StandardScaler().fit(raw[tr]);xt=torch.as_tensor(scaler.transform(raw[tr]),dtype=torch.float32,device=DEVICE);yt=torch.as_tensor(y[tr],dtype=torch.float32,device=DEVICE)
    if len(stop):xv=torch.as_tensor(scaler.transform(raw[stop]),dtype=torch.float32,device=DEVICE);yv=torch.as_tensor(y[stop],dtype=torch.float32,device=DEVICE)
    model=Model(c).to(DEVICE);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01);pos_weight=torch.tensor(2.,device=DEVICE)
    best=float('inf');best_state=None;best_epoch=0;wait=0;maxiter=epochs or max_epochs
    for ep in range(1,maxiter+1):
        model.train();optimizer.zero_grad(set_to_none=True);loss=nn.functional.binary_cross_entropy_with_logits(model(xt),yt,pos_weight=pos_weight)
        if hasattr(model.net,'auxiliary_loss'):loss=loss+model.net.auxiliary_loss(xt)
        if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite loss: {c["id"]}')
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
        if epochs is not None:continue
        model.eval()
        with torch.no_grad():vl=float(nn.functional.binary_cross_entropy_with_logits(model(xv),yv))
        if vl<best-1e-5:best=vl;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};best_epoch=ep;wait=0
        else:wait+=1
        if ep>=30 and wait>=15:break
    if epochs is None:model.load_state_dict(best_state);best_ep=best_epoch
    else:best_ep=epochs
    saved=dict(config=c,scaler=scaler,state={k:v.detach().cpu() for k,v in model.state_dict().items()},training=dict(train_indices=tr.tolist(),early_stop_indices=stop.tolist(),selection_indices=indices.tolist(),seed=seed,best_epoch=best_ep,stopped_epoch=ep,device=str(DEVICE)))
    del model,optimizer,xt,yt
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return saved

def fit_cached(c,X,y,indices,seed,path,epochs=None,max_epochs=200):
    if path.exists():
        with path.open('rb') as f:saved=pickle.load(f)
        assert saved['training']['selection_indices']==indices.tolist() and saved['training']['seed']==seed and saved['config']==c
        return saved
    saved=fit(c,X,y,indices,seed,epochs,max_epochs)
    with path.open('wb') as f:pickle.dump(saved,f,pickle.HIGHEST_PROTOCOL)
    return saved

def predict(saved,X):
    raw=feature_matrix(X,saved['config']);v=saved['scaler'].transform(raw);model=Model(saved['config']).to(DEVICE);model.load_state_dict(saved['state']);model.eval()
    with torch.no_grad():p=torch.sigmoid(model(torch.as_tensor(v,dtype=torch.float32,device=DEVICE))).cpu().numpy()
    del model
    return p

def screen(candidates,X,y,indices,prefix,max_epochs):
    """Screen on a training-only holdout, then discard these scores."""
    tr,va=train_test_split(indices,test_size=.25,stratify=y[indices],random_state=731)
    rows=[]
    for c in candidates:
        path=OUT/'cache'/f'{prefix}_{c["id"]}_screen.json'
        if path.exists():s=json.loads(path.read_text());assert s['selection_indices']==indices.tolist()
        else:
            m=fit_cached(c,X,y,tr,731,OUT/'cache'/f'{prefix}_{c["id"]}_screen.pkl',max_epochs=min(max_epochs,80))
            p=predict(m,X[va]);t,f1=threshold(y[va],p)
            s=dict(id=c['id'],selection_indices=indices.tolist(),validation_indices=va.tolist(),threshold=t,F1=f1,AUC=metric(y[va],p,p>=t)['AUC'],probability=p.tolist(),training=m['training'])
            path.write_text(json.dumps(s,indent=2),encoding='utf-8')
        rows.append(s)
    rank=sorted(rows,key=lambda s:(s['F1'],s['AUC']),reverse=True)
    ids={s['id'] for s in rank[:6]}|{'MLP_w32_d4','ResMLP_w32_d4','Transformer_w32_d4'}
    selected=[c for c in candidates if c['id'] in ids]
    (OUT/'cache'/f'{prefix}_screening.json').write_text(json.dumps(dict(selection_indices=indices.tolist(),shortlist=[c['id'] for c in selected],scores=rank),indent=2),encoding='utf-8')
    print(f'{prefix}: screened {len(candidates)}; shortlist {len(selected)}',flush=True)
    return selected

def select(candidates,X,y,indices,prefix,max_epochs):
    candidates=screen(candidates,X,y,indices,prefix,max_epochs)
    scores=[];splits=list(StratifiedKFold(3,shuffle=True,random_state=123).split(X[indices],y[indices]))
    for i,c in enumerate(candidates,1):
        path=OUT/'cache'/f'{prefix}_{c["id"]}_selection.json'
        if path.exists():s=json.loads(path.read_text());assert s['selection_indices']==indices.tolist();scores.append(s);continue
        p=np.zeros(len(indices));logs=[]
        for j,(it,iv) in enumerate(splits,1):
            train=indices[it];val=indices[iv];foldp=[]
            for base in [42,2026]:
                seed=base+j;model=fit_cached(c,X,y,train,seed,OUT/'cache'/f'{prefix}_{c["id"]}_inner{j}_seed{seed}.pkl',max_epochs=max_epochs)
                foldp.append(predict(model,X[val]));logs.append(dict(inner_fold=j,validation_indices=val.tolist(),**model['training']))
            p[iv]=np.mean(foldp,axis=0)
        t,f1=threshold(y[indices],p);s=dict(config=c,id=c['id'],family=c['family'],selection_indices=indices.tolist(),probability=p.tolist(),threshold=t,inner_F1=f1,inner_AUC=metric(y[indices],p,p>=t)['AUC'],median_epochs=int(np.median([l['best_epoch'] for l in logs])),logs=logs)
        path.write_text(json.dumps(s,indent=2),encoding='utf-8');scores.append(s)
        if i%10==0:print(f'{prefix}: {i}/{len(candidates)} configurations selected',flush=True)
    return sorted(scores,key=lambda s:(s['inner_F1'],s['inner_AUC']),reverse=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--max-epochs',type=int,default=120);a=parser.parse_args()
    assert DEVICE.type=='cuda','This deep architecture sweep is intended for a CUDA GPU.'
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'cache').mkdir(exist_ok=True)
    src=ROOT/'data.xlsx';df=pd.read_excel(src);X=df[FEATURES].to_numpy(float);y=(df.MA>300).to_numpy(int);assert np.isfinite(X).all() and (X>=0).all()
    cs=configs();manifest=dict(source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),features=FEATURES,base_families=FAMILIES,candidates=cs,outer_seeds=OUTER_SEEDS,inner_folds=3,inner_seed=123,seeds=['42+j','2026+j'],max_epochs=a.max_epochs,device=torch.cuda.get_device_name(0),torch_version=torch.__version__,architecture_sha256=hashlib.sha256((ROOT/'deep_architecture_models.py').read_bytes()).hexdigest(),screening=dict(holdout=.25,seed=731,top=6,anchors=['MLP_w32_d4','ResMLP_w32_d4','Transformer_w32_d4'],max_epochs=80),protocol='Repeated nested5x3 with TRAINING-ONLY holdout screening; shortlisted architectures and thresholds selected by two-seed inner OOF; early stop internal20%; all scalers fit only actual fit rows; two-seed outer refit')
    mp=OUT/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==json.loads(json.dumps(manifest)),'Manifest differs, use a new output directory.'
    mp.write_text(json.dumps(manifest,indent=2),encoding='utf-8');start=time.time();repeats=[];folds=[]
    print(f'Start {len(cs)} configs / {len(FAMILIES)} families on {DEVICE}',flush=True)
    for rep,seed in enumerate(OUTER_SEEDS,1):
        pp=np.zeros(len(y));pr=np.zeros(len(y),int);fold_records=[];basepred={c['id']:np.zeros(len(y)) for c in cs}
        for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y),1):
            prefix=f'rep{rep}_outer{fold}';rank=select(cs,X,y,tr,prefix,a.max_epochs);top=rank[0];
            chosen=fit_cached(top['config'],X,y,tr,42+fold,OUT/'cache'/f'{prefix}_{top["id"]}_outer_seed{42+fold}.pkl',epochs=top['median_epochs'],max_epochs=a.max_epochs);second=fit_cached(top['config'],X,y,tr,2026+fold,OUT/'cache'/f'{prefix}_{top["id"]}_outer_seed{2026+fold}.pkl',epochs=top['median_epochs'],max_epochs=a.max_epochs)
            p=np.mean([predict(chosen,X[te]),predict(second,X[te])],axis=0);pred=p>=top['threshold'];pp[te]=p;pr[te]=pred
            row=dict(repeat=rep,outer_seed=seed,fold=fold,train_indices=tr.tolist(),test_indices=te.tolist(),selected=top['id'],threshold=top['threshold'],inner_F1=top['inner_F1'],median_epochs=top['median_epochs'],**metric(y[te],p,pred));fold_records.append(row);folds.append(row)
            np.savez_compressed(OUT/'cache'/f'{prefix}_selected_outer_probability.npz',indices=te,probability=p)
            print(f'{prefix}: {top["id"]}, innerF1={top["inner_F1"]:.4f}, outerF1={row["F1"]:.4f}, recall={row["recall"]:.2f}, epochs={top["median_epochs"]}, elapsed={time.time()-start:.1f}s',flush=True)
        repeats.append(dict(repeat=rep,outer_seed=seed,selection_workflow=metric(y,pp,pr),selected_probability=pp.tolist(),selected_prediction=pr.tolist(),folds=fold_records))
        print('REPEAT',rep,json.dumps(repeats[-1]['selection_workflow']),flush=True)
    print('Final full-data nested selection',flush=True);full=select(cs,X,y,np.arange(len(y)),'final',a.max_epochs);top=full[0];parts=[]
    for seed in [42,2026]:parts.append(fit_cached(top['config'],X,y,np.arange(len(y)),seed,OUT/'cache'/f'final_{top["id"]}_seed{seed}.pkl',epochs=top['median_epochs'],max_epochs=a.max_epochs))
    with (OUT/'deep_optimized_model.pkl').open('wb') as f:pickle.dump(dict(config=top['config'],threshold=top['threshold'],feature_names=FEATURES,parts=parts),f,pickle.HIGHEST_PROTOCOL)
    result=dict(manifest=manifest,repeats=repeats,folds=folds,selection_workflow_mean={k+'_mean':float(np.mean([r['selection_workflow'][k] for r in repeats])) for k in ['F1','AUC','precision','recall','accuracy']},deployment=dict(id=top['id'],config=top['config'],threshold=top['threshold'],inner_F1=top['inner_F1'],median_epochs=top['median_epochs']),final_architecture_ranking=[{k:s[k] for k in ['id','family','threshold','inner_F1','inner_AUC','median_epochs']} for s in full])
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8');pd.DataFrame([{k:r['selection_workflow'][k] for k in ['F1','AUC','precision','recall','accuracy']}|{'repeat':r['repeat']} for r in repeats]).to_csv(OUT/'repeat_metrics.csv',index=False);pd.DataFrame(folds).drop(columns=['train_indices','test_indices']).to_csv(OUT/'fold_metrics.csv',index=False)
    table=df.copy()
    for rep,r in enumerate(repeats,1):
        table[f'rep{rep}_probability']=r['selected_probability'];table[f'rep{rep}_prediction']=r['selected_prediction']
        for f in r['folds']:
            ix=f['test_indices'];table.loc[ix,f'rep{rep}_fold']=f['fold'];table.loc[ix,f'rep{rep}_model']=f['selected'];table.loc[ix,f'rep{rep}_threshold']=f['threshold']
    table.to_csv(OUT/'oof_predictions.csv',index=False)
    print('COMPLETE',json.dumps(result['selection_workflow_mean']),json.dumps(result['deployment']),flush=True)

if __name__=='__main__':main()
