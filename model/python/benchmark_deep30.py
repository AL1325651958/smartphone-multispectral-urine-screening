"""Thirty genuinely deep architecture configurations, paired 5-fold/2-seed validation."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse, copy, hashlib, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, confusion_matrix, precision_score, recall_score, accuracy_score

FEATURES = [f'F{i}' for i in range(1,9)] + ['IR']
SEEDS = [42, 2026]
OUT = Path(__file__).parent / 'outputs/deep30'
torch.set_num_threads(1)

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

def configurations():
    families = ['MLP','ResMLP','GatedMLP','DenseMLP','DCN','WideDeep','CNN1D','GRU','LSTM','Transformer']
    return [dict(id=f'{i*3+j+1:02d}_{family}_{j+1}',family=family,width=w,depth=d,dropout=drop)
            for i,family in enumerate(families)
            for j,(w,d,drop) in enumerate([(16,2,0.0),(32,3,0.1),(64,4,0.2)])]

class DeepModel(nn.Module):
    def __init__(self, cfg):
        super().__init__(); self.cfg=cfg; family=cfg['family']; w=cfg['width']; d=cfg['depth']; drop=cfg['dropout']
        self.family=family
        if family in ['MLP','WideDeep']:
            layers=[]; dim=9
            for _ in range(d):
                layers.extend([nn.Linear(dim,w),nn.ReLU(),nn.Dropout(drop)]);dim=w
            self.deep=nn.Sequential(*layers);self.head=nn.Linear(w,1)
            if family=='WideDeep':self.wide=nn.Linear(9,1,bias=False)
        elif family in ['ResMLP','GatedMLP']:
            self.input=nn.Linear(9,w)
            self.blocks=nn.ModuleList([nn.Sequential(nn.LayerNorm(w),nn.Linear(w,w),nn.GELU(),nn.Dropout(drop),nn.Linear(w,w)) for _ in range(d)])
            if family=='GatedMLP':self.gates=nn.ModuleList([nn.Linear(w,w) for _ in range(d)])
            self.head=nn.Linear(w,1)
        elif family=='DenseMLP':
            self.layers=nn.ModuleList([nn.Sequential(nn.Linear(9+k*w,w),nn.ReLU(),nn.Dropout(drop)) for k in range(d)])
            self.head=nn.Linear(9+d*w,1)
        elif family=='DCN':
            self.cross_weights=nn.ParameterList([nn.Parameter(torch.randn(9)*.03) for _ in range(d)])
            self.cross_biases=nn.ParameterList([nn.Parameter(torch.zeros(9)) for _ in range(d)])
            layers=[nn.Linear(9,w),nn.ReLU()]
            for _ in range(d-1):layers.extend([nn.Linear(w,w),nn.ReLU(),nn.Dropout(drop)])
            self.deep=nn.Sequential(*layers);self.head=nn.Linear(9+w,1)
        elif family=='CNN1D':
            layers=[];ch=1
            for _ in range(d):
                layers.extend([nn.Conv1d(ch,w,3,padding=1),nn.GELU(),nn.Dropout(drop)]);ch=w
            self.conv=nn.Sequential(*layers);self.head=nn.Linear(w*9,1)
        elif family in ['GRU','LSTM']:
            cls=nn.GRU if family=='GRU' else nn.LSTM
            self.rnn=cls(1,w,num_layers=d,batch_first=True,dropout=drop)
            self.head=nn.Linear(w*9,1)
        elif family=='Transformer':
            self.embed=nn.Linear(1,w);self.position=nn.Parameter(torch.randn(1,9,w)*.02)
            layer=nn.TransformerEncoderLayer(w,4,dim_feedforward=w*2,dropout=drop,batch_first=True,activation='gelu')
            self.encoder=nn.TransformerEncoder(layer,d,enable_nested_tensor=False)
            self.head=nn.Linear(w*9,1)
        else:raise ValueError(family)

    def forward(self,x):
        f=self.family
        if f in ['MLP','WideDeep']:
            out=self.head(self.deep(x))
            if f=='WideDeep':out=out+self.wide(x)
        elif f in ['ResMLP','GatedMLP']:
            h=torch.relu(self.input(x))
            for i,block in enumerate(self.blocks):
                delta=block(h)
                if f=='GatedMLP':delta=delta*torch.sigmoid(self.gates[i](h))
                h=h+delta
            out=self.head(h)
        elif f=='DenseMLP':
            h=x
            for layer in self.layers:h=torch.cat([h,layer(h)],dim=1)
            out=self.head(h)
        elif f=='DCN':
            cross=x
            for w,b in zip(self.cross_weights,self.cross_biases):cross=x*(cross*w).sum(1,keepdim=True)+b+cross
            out=self.head(torch.cat([cross,self.deep(x)],1))
        elif f=='CNN1D':out=self.head(self.conv(x.unsqueeze(1)).flatten(1))
        elif f in ['GRU','LSTM']:out=self.head(self.rnn(x.unsqueeze(-1))[0].flatten(1))
        else:out=self.head(self.encoder(self.embed(x.unsqueeze(-1))+self.position).flatten(1))
        return out.squeeze(1)

def scores(y,p):
    pred=p>=.5;cm=confusion_matrix(y,pred,labels=[0,1]);tn,fp,fn,tp=cm.ravel()
    return dict(F1=float(f1_score(y,pred,zero_division=0)),AUC=float(roc_auc_score(y,p)),
        precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred)),
        accuracy=float(accuracy_score(y,pred)),specificity=float(tn/(tn+fp)),
        TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),confusion_matrix=cm.tolist())

def fit(cfg,X,y,outer_train,seed,max_epochs=220):
    # Early stopping uses an internal validation subset of the outer TRAINING rows.
    seed_all(seed)
    tr,va=train_test_split(outer_train,test_size=.2,stratify=y[outer_train],random_state=seed)
    scaler=StandardScaler().fit(X[tr]);xt=torch.tensor(scaler.transform(X[tr]),dtype=torch.float32)
    xv=torch.tensor(scaler.transform(X[va]),dtype=torch.float32);yt=torch.tensor(y[tr],dtype=torch.float32);yv=torch.tensor(y[va],dtype=torch.float32)
    model=DeepModel(cfg);weight=float((y[tr]==0).sum()/(y[tr]==1).sum())
    lossfn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight));opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    best=float('inf');state=None;bestepoch=0;wait=0
    for epoch in range(1,max_epochs+1):
        model.train();opt.zero_grad();loss=lossfn(model(xt),yt)
        if hasattr(model,'auxiliary_loss'):loss=loss+model.auxiliary_loss(xt)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
        model.eval()
        with torch.no_grad():vl=float(lossfn(model(xv),yv))
        if vl<best-1e-5:best=vl;state=copy.deepcopy(model.state_dict());bestepoch=epoch;wait=0
        else:wait+=1
        if epoch>=40 and wait>=30:break
    model.load_state_dict(state);model.eval()
    return model,scaler,dict(best_epoch=bestepoch,stopped_epoch=epoch,validation_loss=best,
        fit_indices=tr.tolist(),early_stop_indices=va.tolist(),pos_weight=weight)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--max-epochs',type=int,default=220);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'fold_models').mkdir(exist_ok=True)
    source=Path(__file__).with_name('data.xlsx');df=pd.read_excel(source);X=df[FEATURES].to_numpy(dtype=float);y=(df.MA.to_numpy()>300).astype(int)
    assert X.shape==(500,9) and np.isfinite(X).all()
    source_hash=hashlib.sha256(source.read_bytes()).hexdigest()
    prior_manifest=OUT/'manifest.json'
    if prior_manifest.exists():
        prior=json.loads(prior_manifest.read_text(encoding='utf-8'))
        if prior['source_sha256']!=source_hash:
            raise ValueError('Source data changed: move the existing output directory before training; old checkpoints must not be reused.')
        if prior.get('max_epochs',220)!=args.max_epochs:
            raise ValueError('Epoch budget changed: move the existing output directory before training.')
    configs=configurations();manifest=dict(features=FEATURES,seeds=SEEDS,outer_folds=5,threshold=.5,configs=configs,max_epochs=args.max_epochs,
        source_sha256=source_hash,torch_version=torch.__version__,
        protocol='Shared stratified 5 folds (seed=17); 2 training seeds; inner 20% early stop; weighted BCE; fixed threshold=.5; CPU deterministic seed')
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    split=list(StratifiedKFold(5,shuffle=True,random_state=17).split(X,y));results=[];start=time.time()
    for cfg in configs:
        path=OUT/f"{cfg['id']}.json"
        if path.exists():
            saved=json.loads(path.read_text());results.append(saved['summary']);print('Resume',cfg['id'],flush=True);continue
        ps=np.full((len(SEEDS),len(y)),np.nan);logs=[]
        for si,seed in enumerate(SEEDS):
            for fi,(train,test) in enumerate(split,start=1):
                checkpoint=OUT/'fold_models'/f"{cfg['id']}_s{seed}_f{fi}.pt"
                if checkpoint.exists():
                    saved=torch.load(checkpoint,weights_only=False);model=DeepModel(cfg);model.load_state_dict(saved['state']);scaler=saved['scaler'];info=saved['training']
                else:
                    model,scaler,info=fit(cfg,X,y,train,seed+fi,args.max_epochs)
                    torch.save(dict(config=cfg,state=model.state_dict(),scaler=scaler,training=info,test_indices=test.tolist(),seed=seed,fold=fi),checkpoint)
                model.eval()
                with torch.no_grad():ps[si,test]=torch.sigmoid(model(torch.tensor(scaler.transform(X[test]),dtype=torch.float32))).numpy()
                logs.append(dict(seed=seed,fold=fi,test_indices=test.tolist(),**info,**scores(y[test],ps[si,test])))
                print(f"{cfg['id']} seed={seed} fold={fi} best_epoch={info['best_epoch']} elapsed={time.time()-start:.1f}s",flush=True)
        assert np.isfinite(ps).all()
        avg=ps.mean(0);metrics=scores(y,avg);rep=[scores(y,p) for p in ps]
        summary=dict(**cfg,**metrics,F1_seed_mean=float(np.mean([r['F1'] for r in rep])),F1_seed_sd=float(np.std([r['F1'] for r in rep],ddof=1)),
            AUC_seed_mean=float(np.mean([r['AUC'] for r in rep])),AUC_seed_sd=float(np.std([r['AUC'] for r in rep],ddof=1)),
            parameters=sum(p.numel() for p in DeepModel(cfg).parameters()),fits=len(logs))
        path.write_text(json.dumps(dict(summary=summary,folds=logs,seed_metrics=rep,probabilities=ps.tolist(),ensemble_probability=avg.tolist()),indent=2),encoding='utf-8')
        results.append(summary);pd.DataFrame(results).drop(columns='confusion_matrix').to_csv(OUT/'comparison.csv',index=False)
    results=sorted(results,key=lambda r:(r['F1'],r['AUC']),reverse=True)
    (OUT/'results.json').write_text(json.dumps(dict(manifest=manifest,models=results),indent=2),encoding='utf-8')
    pd.DataFrame(results).drop(columns='confusion_matrix').to_csv(OUT/'comparison.csv',index=False)
    # Export paired, row-level OOF predictions for all models and repetitions.
    predictions=[]
    for r in results:
        detail=json.loads((OUT/f"{r['id']}.json").read_text())
        for i in range(len(y)):
            predictions.append(dict(model=r['id'],excel_row=i+2,id=int(df.iloc[i,0]),label=int(y[i]),probability_seed42=detail['probabilities'][0][i],
                probability_seed2026=detail['probabilities'][1][i],ensemble_probability=detail['ensemble_probability'][i],prediction=int(detail['ensemble_probability'][i]>=.5)))
    pd.DataFrame(predictions).to_csv(OUT/'all_oof_predictions.csv',index=False)
    print(f'COMPLETE {len(configs)} configurations, {len(set(c["family"] for c in configs))} architecture families',flush=True)

if __name__=='__main__':main()
