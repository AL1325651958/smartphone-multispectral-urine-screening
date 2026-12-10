"""Predict MA>300 from F1..F8 and IR with the saved preprocessing pipeline."""
import argparse,pickle
from pathlib import Path
import numpy as np
import pandas as pd
from test_preprocessing import predict,ROOT,OUT,FEATURES
from predict_error_improved import infer as previous_infer

def infer(saved,X):
    ps=[previous_infer(part['saved'],X)[0] if part['kind']=='previous' else predict(part['saved'],X) for part in saved['parts']]
    p=sum(w*q for w,q in zip(saved['weights'],ps));return p,(p>=saved['threshold']).astype(int)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--model',type=Path,default=OUT/'preprocessing_model.pkl');a=p.parse_args()
    if a.output.suffix.lower()!='.csv' or a.output.resolve() in [a.input.resolve(),a.model.resolve()]:p.error('Output must be a separate CSV')
    if a.output.exists():p.error('Output exists; choose a new filename')
    with a.model.open('rb') as f:saved=pickle.load(f)
    df=pd.read_csv(a.input) if a.input.suffix.lower()=='.csv' else pd.read_excel(a.input)
    missing=set(FEATURES)-set(df.columns)
    if missing:raise ValueError(f'Missing channels: {sorted(missing)}')
    X=df[FEATURES].apply(pd.to_numeric,errors='raise').to_numpy(float)
    if not len(X) or not np.isfinite(X).all() or (X<0).any() or (X.sum(1)<=0).any() or (X[:,:8].sum(1)<=0).any():raise ValueError('Channels must be finite, nonnegative, with positive total and visible total')
    score,pred=infer(saved,X)
    assert np.isfinite(score).all() and ((score>=0)&(score<=1)).all()
    df['模型异常评分']=score;df['分类阈值']=saved['threshold'];df['预测标签']=pred;df['预测状态']=np.where(pred,'异常','正常')
    a.output.parent.mkdir(parents=True,exist_ok=True);df.to_csv(a.output,index=False,encoding='utf-8-sig');print(f'{len(df)} rows -> {a.output}')

if __name__=='__main__':main()
