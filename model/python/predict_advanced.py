"""Predict with a saved deep or extended-classical MA abnormality model."""
import argparse,pickle,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
if (ROOT/'.model_deps').exists():sys.path.insert(0,str(ROOT/'.model_deps'))

def infer(saved,X,device='cpu'):
    if 'members' in saved:
        from explore_multimodel import predict
        p=np.mean([np.mean([predict(part,X) for part in member['parts']],axis=0) for member in saved['members']],axis=0)
    else:
        import torch
        import explore_deep_architectures as d
        if device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA is unavailable')
        d.DEVICE=torch.device(device)
        p=np.mean([d.predict(part,X) for part in saved['parts']],axis=0)
    return p,(p>=saved['threshold']).astype(int)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=parser.parse_args()
    if args.output.suffix.lower()!='.csv' or args.output.resolve() in [args.input.resolve(),args.model.resolve()]:parser.error('Output must be a separate CSV; do not overwrite input/model')
    with args.model.open('rb') as f:saved=pickle.load(f)
    df=pd.read_csv(args.input) if args.input.suffix.lower()=='.csv' else pd.read_excel(args.input)
    missing=set(saved['feature_names'])-set(df.columns)
    if missing:raise ValueError(f'Missing columns: {sorted(missing)}')
    X=df[saved['feature_names']].apply(pd.to_numeric,errors='raise').to_numpy(float)
    if not len(X) or not np.isfinite(X).all() or (X<0).any():raise ValueError('Input features must be finite nonnegative numbers, without missing values')
    p,label=infer(saved,X,args.device)
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise RuntimeError('Invalid model output')
    df['模型异常评分']=p;df['分类阈值']=saved['threshold'];df['预测标签']=label;df['预测状态']=np.where(label,'异常','正常')
    args.output.parent.mkdir(parents=True,exist_ok=True);df.to_csv(args.output,index=False,encoding='utf-8-sig')
    print(f"{saved.get('id',saved.get('config',{}).get('id'))}: {len(df)} rows -> {args.output}")

if __name__=='__main__':main()
