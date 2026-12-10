"""Predict MA>300 from F1..F8 and IR using the saved F1 exploration pipeline."""
import argparse,pickle
from pathlib import Path
import numpy as np
import pandas as pd
from explore_f1_frontier import ROOT,OUT,FEATURES,predict,combine
from predict_error_improved import infer as previous_infer
from predict_preprocessing import infer as preprocessing_infer

def infer(saved,X):
    scores=[]
    for part in saved['parts']:
        if part['kind']=='previous':scores.append(previous_infer(part['saved'],X)[0])
        elif part['kind']=='reference50':scores.append(preprocessing_infer(part['saved'],X)[0])
        elif part['kind']=='nested':scores.append(infer(part['saved'],X)[0])
        elif part['kind']=='metric':
            from explore_metric_models import predict as metric_predict
            scores.append(metric_predict(part['saved'],X))
        else:scores.append(predict(part['saved'],X))
    prob=combine(scores,saved['weights'],saved['operation']);return prob,(prob>=saved['threshold']).astype(int)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--model',type=Path,default=OUT/'f1_frontier_model.pkl');a=parser.parse_args()
    if a.output.suffix.lower()!='.csv' or a.output.resolve() in [a.input.resolve(),a.model.resolve()] or a.output.exists():parser.error('Output must be a new separate CSV')
    df=pd.read_csv(a.input) if a.input.suffix.lower()=='.csv' else pd.read_excel(a.input)
    missing=set(FEATURES)-set(df.columns)
    if missing:raise ValueError(f'Missing AS7341 channels: {sorted(missing)}')
    X=df[FEATURES].apply(pd.to_numeric,errors='raise').to_numpy(float)
    if not len(X) or not np.isfinite(X).all() or (X<0).any() or (X.sum(1)<=0).any() or (X[:,:8].sum(1)<=0).any():raise ValueError('Require finite nonnegative channel readings and positive total/visible total')
    with a.model.open('rb') as f:s=pickle.load(f)
    prob,pred=infer(s,X);assert np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
    df['模型异常评分']=prob;df['分类阈值']=s['threshold'];df['预测标签']=pred;df['预测状态']=np.where(pred,'异常','正常');a.output.parent.mkdir(exist_ok=True,parents=True);df.to_csv(a.output,index=False,encoding='utf-8-sig');print(f'{len(df)} rows -> {a.output}')

if __name__=='__main__':main()
