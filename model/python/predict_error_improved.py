"""AS7341 channel inference; no MA is required or used at inference."""
import argparse,pickle
from pathlib import Path
import numpy as np
import pandas as pd
from improve_errors import predict,FEATURES,ROOT
from predict_advanced import infer as baseline_infer

def infer(saved,X):
    probs=[baseline_infer(p['saved'],X)[0] if p['kind']=='baseline' else predict(p['saved'],X) for p in saved['parts']]
    p=sum(w*q for w,q in zip(saved['weights'],probs));pred=(p>=saved['threshold']).astype(int)
    band=saved.get('review_margin');review=np.abs(p-saved['threshold'])<=band if band is not None else np.zeros(len(X),bool)
    return p,pred,review

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--model',type=Path,default=ROOT/'outputs/error_improved/error_improved_model.pkl');a=parser.parse_args()
    if a.output.suffix.lower()!='.csv' or a.output.resolve() in [a.input.resolve(),a.model.resolve()]:parser.error('Output must be a separate CSV')
    with a.model.open('rb') as f:saved=pickle.load(f)
    df=pd.read_csv(a.input) if a.input.suffix.lower()=='.csv' else pd.read_excel(a.input)
    missing=set(FEATURES)-set(df.columns)
    if missing:raise ValueError(f'Missing AS7341 channels: {sorted(missing)}')
    X=df[FEATURES].apply(pd.to_numeric,errors='raise').to_numpy(float)
    if not len(X) or not np.isfinite(X).all() or (X<0).any():raise ValueError('Channel readings must be finite nonnegative numbers without missing values')
    p,pred,review=infer(saved,X);assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    df['模型异常评分']=p;df['分类阈值']=saved['threshold'];df['预测标签']=pred;df['预测状态']=np.where(pred,'异常','正常');df['边界复测建议']=review
    a.output.parent.mkdir(parents=True,exist_ok=True);df.to_csv(a.output,index=False,encoding='utf-8-sig');print(f'{len(df)} rows -> {a.output}')
if __name__=='__main__':main()
