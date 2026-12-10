"""24 tabular neural variants evaluated with train-only stopping and nested folds."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,pickle,hashlib,time,random,warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd,torch
from torch import nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold,train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from modern_neural_models import Network,contrastive
from optimize_f1 import FEATURES,threshold,metric
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'outputs/modern_neural'
MAX_EPOCHS=180;torch.set_num_threads(1)

def configurations():
    cs=[]
    def add(family,mode='log',depth=3,loss='bce',pretrain=False):
        cs.append(dict(id=f'{family}_{mode}_d{depth}_{loss}'+('_masked' if pretrain else ''),family=family,mode=mode,depth=depth,width=32,dropout=.15,loss=loss,pretrain=pretrain,lr=.0015,weight_decay=.02,positive_weight=2.))
    for family in ['FTTransformer','SplineKAN','RBFKAN','SoftNODE','AttentiveSteps','GatedCross','ConvAttention','PreNormResNet']:
        for mode in ['log','clrlevel']:add(family,mode)
    add('FTTransformer',depth=6);add('PreNormResNet',depth=12)
    add('FTTransformer',loss='softf1');add('PreNormResNet',loss='focal')
    add('PreNormResNet',loss='auxMA');add('FTTransformer',loss='auxMA')
    add('PreNormResNet',loss='contrastive');add('FTTransformer',pretrain=True)
    assert len(cs)==24;return cs

def features(X,mode):
    if mode.startswith('diff_'):
        from channel_difference_features import features as difference_features
        return difference_features(X,mode)
    if mode=='log':return np.log1p(X)
    if mode!='clrlevel':raise ValueError(mode)
    z=np.log(X+.5);clr=z-z.mean(1,keepdims=True)
    return np.c_[clr,np.log1p(X.sum(1))]

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)

def train_phase(c,X,y,ma,tr,seed,stop=None,epochs=None):
    seed_all(seed);stop=np.array([],int) if stop is None else stop
    raw=features(X,c['mode']);scaler=StandardScaler().fit(raw[tr])
    x=torch.tensor(scaler.transform(raw[tr]),dtype=torch.float32);target=torch.tensor(y[tr],dtype=torch.float32)
    if len(stop):xv=torch.tensor(scaler.transform(raw[stop]),dtype=torch.float32);yv=torch.tensor(y[stop],dtype=torch.float32)
    ml=np.log1p(ma[tr]);mmean=float(ml.mean());mscale=float(max(ml.std(),1e-6));mt=torch.tensor((ml-mmean)/mscale,dtype=torch.float32)
    model=Network(c,x.shape[1])
    if c['family']=='RetrievalAttention':model.set_memory(x,target)
    opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    if c['pretrain']:
        for _ in range(40):
            model.train();mask=torch.rand_like(x)<.25;masked=x.masked_fill(mask,0)
            opt.zero_grad(set_to_none=True);rec=model.decoder(model.encode(masked));loss=F.mse_loss(rec[mask],x[mask]);loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        opt=torch.optim.AdamW(model.parameters(),lr=c['lr'],weight_decay=c['weight_decay'])
    best=float('inf');best_epoch=0;wait=0;history=[]
    for ep in range(1,(epochs or MAX_EPOCHS)+1):
        model.train();opt.zero_grad(set_to_none=True);h=model.encode(x);logits=model.head(h).squeeze(-1)
        base=F.binary_cross_entropy_with_logits(logits,target,pos_weight=torch.tensor(c['positive_weight']))
        if c['loss']=='focal':
            probability=torch.sigmoid(logits);pt=torch.where(target.bool(),probability,1-probability)
            loss=((1-pt).pow(2)*F.binary_cross_entropy_with_logits(logits,target,reduction='none')*torch.where(target.bool(),2.,1.)).mean()
        elif c['loss']=='softf1':
            probability=torch.sigmoid(logits);soft=1-2*(probability*target).sum()/(probability.sum()+target.sum()+1e-6)
            loss=.5*base+.5*soft
        elif c['loss']=='auxMA':loss=base+.15*F.smooth_l1_loss(model.aux(h).squeeze(-1),mt)
        elif c['loss']=='contrastive':loss=base+.03*contrastive(h,target)
        else:loss=base
        if not torch.isfinite(loss):raise RuntimeError(f'Nonfinite {c["id"]}')
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        if len(stop):
            model.eval()
            with torch.no_grad():vl=float(F.binary_cross_entropy_with_logits(model(xv),yv))
            history.append(vl)
            if vl<best-1e-5:best=vl;best_epoch=ep;wait=0
            else:wait+=1
            if ep>=25 and wait>=18:break
    saved=dict(config=c,scaler=scaler,state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},train_indices=tr.tolist(),seed=seed,epochs=ep,n_parameters=sum(p.numel() for p in model.parameters()),ma_target_mean=mmean,ma_target_scale=mscale)
    return saved,dict(best_epoch=best_epoch,stopped_epoch=ep,early_stop_indices=stop.tolist(),early_train_indices=tr.tolist(),early_scaler_mean=scaler.mean_.tolist(),early_scaler_var=scaler.var_.tolist(),validation_losses=history)

def fit(c,X,y,ma,tr,seed,path):
    if path.exists():
        with path.open('rb') as f:s=pickle.load(f)
        assert s['config']==c and s['train_indices']==tr.tolist() and s['seed']==seed;return s
    it,iv=train_test_split(tr,test_size=.2,stratify=y[tr],random_state=seed)
    _,selection=train_phase(c,X,y,ma,it,seed,iv)
    # Reinitialize and refit every supplied training row at the selected epoch count.
    saved,_=train_phase(c,X,y,ma,tr,seed,epochs=max(selection['best_epoch'],1));saved['stopping']=selection
    with path.open('wb') as f:pickle.dump(saved,f,pickle.HIGHEST_PROTOCOL)
    return saved

def predict(s,X):
    v=s['scaler'].transform(features(X,s['config']['mode']));model=Network(s['config'],v.shape[1])
    if s['config']['family']=='RetrievalAttention':model.set_memory(torch.zeros(len(s['train_indices']),v.shape[1]),torch.zeros(len(s['train_indices'])))
    model.load_state_dict(s['state']);model.eval()
    with torch.no_grad():return torch.sigmoid(model(torch.tensor(v,dtype=torch.float32))).numpy().astype(float)

def worker(args):
    c,X,y,ma,tr,te,prefix,fold=args;path=OUT/'cache'/f'{prefix}_{c["id"]}_selection.json'
    with threadpool_limits(limits=1):
        if path.exists():s=json.loads(path.read_text(encoding='utf-8'));assert s['selection_indices']==tr.tolist()
        else:
            p=np.zeros(len(tr));epochs=[]
            for j,(it,iv) in enumerate(StratifiedKFold(5,shuffle=True,random_state=123).split(X[tr],y[tr]),1):
                saved=fit(c,X,y,ma,tr[it],200+j,OUT/'cache'/f'{prefix}_{c["id"]}_inner{j}.pkl');p[iv]=predict(saved,X[tr[iv]]);epochs.append(saved['epochs'])
            t,f=threshold(y[tr],p);s=dict(id=c['id'],config=c,probability=p.tolist(),selection_indices=tr.tolist(),threshold=t,inner_F1=f,inner_AUC=metric(y[tr],p,p>=t)['AUC'],epochs=epochs)
            path.write_text(json.dumps(s,indent=2),encoding='utf-8')
        if len(te):
            model=fit(c,X,y,ma,tr,200+fold,OUT/'cache'/f'{prefix}_{c["id"]}_outer.pkl');outer=predict(model,X[te])
        else:outer=None
        return s,outer

def rows_for(scores,y,reference):
    rows=[dict(s,members=[s['id']],weights=[1.]) for s in scores]
    def add(id,members,weights):
        p=np.stack([s['probability'] for s in members],1)@np.array(weights);t,f=threshold(y,p)
        row=dict(id=id,members=[s['id'] for s in members],weights=weights,probability=p.tolist(),threshold=t,inner_F1=f,inner_AUC=metric(y,p,p>=t)['AUC']);rows.append(row);return row
    best=max(scores,key=lambda s:(s['inner_F1'],s['inner_AUC']));auc=max(scores,key=lambda s:(s['inner_AUC'],s['inner_F1']))
    rows.extend([dict(best,id='NeuralF1Selection',choice=best['id'],members=[best['id']],weights=[1.]),dict(auc,id='NeuralAUCSelection',choice=auc['id'],members=[auc['id']],weights=[1.])])
    topf=sorted(scores,key=lambda s:(s['inner_F1'],s['inner_AUC']),reverse=True)[:3];topa=sorted(scores,key=lambda s:(s['inner_AUC'],s['inner_F1']),reverse=True)[:3]
    add('NeuralTop3F1',topf,[1/3]*3);add('NeuralTop3AUC',topa,[1/3]*3)
    add(f'NeuralMean{len(scores)}',scores,[1/len(scores)]*len(scores))
    rows.append(dict(reference,members=['LocalFusionReference'],weights=[1.]))
    for id in ['NeuralF1Selection','NeuralAUCSelection','NeuralTop3F1','NeuralTop3AUC']:
        base=next(s for s in rows if s['id']==id)
        for w in [.25,.5,.75]:add(f'Blend_{id}_{w}',[reference,base],[1-w,w])
    chosen=max(rows,key=lambda s:(s['inner_F1'],s['inner_AUC']))
    rows.append(dict(chosen,id='AllSelection',choice=chosen['id']))
    return rows

def reference(X,y,tr,prefix):
    import refine_local_f1 as local
    # No need to repeat local meta-model searches: reproduce the fixed reference components.
    refs=local.b.refs(X,y,tr,prefix);scores=[local.b.inner(c,X,y,tr,prefix) for c in local.b.configs()]
    lookup={s['id']:s for s in refs+scores};p=.25*np.array(lookup['DiverseReference']['probability'])+.75*np.mean([lookup[id]['probability'] for id in local.STACK_IDS],0)
    t,f=threshold(y[tr],p)
    return dict(id='LocalFusionReference',probability=p.tolist(),threshold=t,inner_F1=f,inner_AUC=metric(y[tr],p,p>=t)['AUC'])

def probability(row,lookup,values):
    if row['id'] in values:return values[row['id']]
    return np.stack([values[id] if id in values else probability(lookup[id],lookup,values) for id in row['members']],1)@np.array(row['weights'])

def deploy(row,rows,X,y,ma,path):
    configs={c['id']:c for c in configurations()};lookup={s['id']:s for s in rows}
    def part(id):
        if id in configs:return dict(kind='neural',saved=fit(configs[id],X,y,ma,np.arange(len(y)),200,OUT/'cache'/f'final_{id}.pkl'))
        if id=='LocalFusionReference':
            with (ROOT/'outputs/f1_local_v2/refined/candidate_blend0707_model.pkl').open('rb') as f:return dict(kind='local',saved=pickle.load(f))
        return dict(kind='nested',saved=node(lookup[id]))
    def node(row):return dict(id=row['id'],feature_names=FEATURES,threshold=row['threshold'],members=row['members'],weights=row['weights'],parts=[part(id) for id in row['members']])
    saved=node(row)
    with path.open('wb') as f:pickle.dump(saved,f,pickle.HIGHEST_PROTOCOL)
    return dict(id=row['id'],choice=row.get('choice',row['id']),threshold=row['threshold'],members=row['members'],weights=row['weights'],model=path.name)

def main():
    OUT.mkdir(exist_ok=True,parents=True);(OUT/'cache').mkdir(exist_ok=True)
    df=pd.read_excel(ROOT/'data.xlsx');X=df[FEATURES].to_numpy(float);ma=df.MA.to_numpy(float);y=(ma>300).astype(int);cs=configurations()
    manifest=dict(source_sha256=hashlib.sha256((ROOT/'data.xlsx').read_bytes()).hexdigest(),configs=cs,features=FEATURES,outer_seeds=[17,29],inner_seed=123,max_epochs=MAX_EPOCHS,stopping='Separate 20% of each fit for BCE stopping, then reinitialize/refit all fit training rows at selected epoch; no external validation labels in fit',implementation='Local inspired implementations; no external pretrained weights',reference='Previously reviewed candidate reused exploratorily')
    manifest_path=OUT/'manifest.json'
    if manifest_path.exists():assert json.loads(manifest_path.read_text(encoding='utf-8'))==manifest
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8');repeats=[];folds=[];start=time.time()
    with ProcessPoolExecutor(max_workers=4) as pool,threadpool_limits(limits=1):
        for rep,seed in enumerate([17,29],1):
            art=np.load(ROOT/f'outputs/f1_local_v2/refined/candidate_oof_repeat{rep}.npz');allp={};allpred={}
            for fold,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y),1):
                prefix=f'rep{rep}_outer{fold}';values=dict(LocalFusionReference=art['Fixed3BlendDiverseReference_0.75'][0,te]);scores=[]
                for s,outer in pool.map(worker,[(c,X,y,ma,tr,te,prefix,fold) for c in cs]):
                    scores.append(s);values[s['id']]=outer
                    print(prefix,s['id'],'innerF1',round(s['inner_F1'],4),'elapsed',round(time.time()-start,1),flush=True)
                ref=reference(X,y,tr,prefix);rows=rows_for(scores,y[tr],ref);lookup={s['id']:s for s in rows}
                for s in rows:
                    p=probability(s,lookup,values);allp.setdefault(s['id'],np.zeros(len(y)))[te]=p;allpred.setdefault(s['id'],np.zeros(len(y),int))[te]=p>=s['threshold']
                chosen=lookup['NeuralF1Selection'];folds.append(dict(repeat=rep,fold=fold,train_indices=tr.tolist(),test_indices=te.tolist(),selected=chosen['choice'],threshold=chosen['threshold'],inner_F1=chosen['inner_F1'],**metric(y[te],allp[chosen['id']][te],allpred[chosen['id']][te])))
                print('FOLD',rep,fold,folds[-1]['selected'],folds[-1]['F1'],flush=True)
            repeats.append(dict(repeat=rep,selection_workflow=metric(y,allp['NeuralF1Selection'],allpred['NeuralF1Selection']),selected_probability=allp['NeuralF1Selection'].tolist(),selected_prediction=allpred['NeuralF1Selection'].tolist(),candidate_comparison=[dict(id=id,**metric(y,allp[id],allpred[id])) for id in allp]));np.savez_compressed(OUT/f'candidate_oof_repeat{rep}.npz',**{id:np.stack([allp[id],allpred[id]]) for id in allp})
            (OUT/'progress.json').write_text(json.dumps(dict(repeats=repeats,folds=folds),indent=2),encoding='utf-8');print('REPEAT',rep,repeats[-1]['selection_workflow'],flush=True)
        tr=np.arange(len(y));scores=[s for s,_ in pool.map(worker,[(c,X,y,ma,tr,np.array([],int),'final',0) for c in cs])];rows=rows_for(scores,y,reference(X,y,tr,'final'));lookup={s['id']:s for s in rows}
        deployments={}
        for id,name in [('NeuralF1Selection','neural_f1_model.pkl'),('NeuralAUCSelection','neural_auc_model.pkl'),('NeuralTop3AUC','neural_top3_model.pkl'),('AllSelection','neural_local_model.pkl')]:deployments[id]=deploy(lookup[id],rows,X,y,ma,OUT/name)
    result=dict(manifest=manifest,repeats=repeats,folds=folds,selection_mean={k:float(np.mean([r['selection_workflow'][k] for r in repeats])) for k in ['F1','AUC','precision','recall','accuracy','FP','FN']},deployments=deployments,final_ranking=[{k:v for k,v in s.items() if k not in ['probability','selection_indices']} for s in sorted(rows,key=lambda s:(s['inner_F1'],s['inner_AUC']),reverse=True)])
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print('COMPLETE',result['selection_mean'],deployments,flush=True)

if __name__=='__main__':main()
