"""Saved local-kernel, learned fusion and stacked model inference, no MA input."""
import argparse,pickle
from pathlib import Path
import numpy as np
import pandas as pd
import optimize_local_f1 as b
from predict_f1_frontier import infer as frontier_infer
from predict_error_improved import infer as previous_infer

def infer(saved,X):
    ps=[]
    for part in saved['parts']:
        if part['kind']=='local':ps.append(b.predict(part['saved'],X))
        elif part['kind']=='frontier':ps.append(frontier_infer(part['saved'],X)[0])
        elif part['kind']=='previous':ps.append(previous_infer(part['saved'],X)[0])
        else:ps.append(infer(part['saved'],X)[0])
    P=np.stack(ps,1)
    if saved['operation']=='stack':
        from refine_local_f1 import transform
        prob=saved['meta_model'].predict_proba(saved['meta_scaler'].transform(transform(P,saved.get('meta_transform','raw'))))[:,1]
    else:prob=P@np.array(saved['weights'])
    return prob,(prob>=saved['threshold']).astype(int)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--model',type=Path,default=b.OUT/'local_f1_model.pkl');a=p.parse_args()
    if a.output.suffix.lower()!='.csv' or a.output.exists() or a.output.resolve() in [a.input.resolve(),a.model.resolve()]:p.error('Output must be a new separate CSV')
    df=pd.read_csv(a.input) if a.input.suffix.lower()=='.csv' else pd.read_excel(a.input);missing=set(b.b.FEATURES)-set(df.columns)
    if missing:raise ValueError(f'Missing AS7341 channels {sorted(missing)}')
    X=df[b.b.FEATURES].apply(pd.to_numeric,errors='raise').to_numpy(float)
    if not len(X) or not np.isfinite(X).all() or (X<0).any() or (X.sum(1)<=0).any() or (X[:,:8].sum(1)<=0).any():raise ValueError('Channels must be finite nonnegative with positive total/visible total')
    with a.model.open('rb') as f:s=pickle.load(f)
    prob,pred=infer(s,X);assert np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all();df['模型异常评分']=prob;df['分类阈值']=s['threshold'];df['预测标签']=pred;df['预测状态']=np.where(pred,'异常','正常');a.output.parent.mkdir(exist_ok=True,parents=True);df.to_csv(a.output,index=False,encoding='utf-8-sig');print(f'{len(df)} rows -> {a.output}')

if __name__=='__main__':main()
