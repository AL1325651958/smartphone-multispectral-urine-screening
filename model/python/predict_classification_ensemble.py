"""Predict with the same fitted classification ensemble deployed in the APP."""
import argparse,pickle
from pathlib import Path
import numpy as np
import pandas as pd
from predict_local_f1 import infer

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=Path(__file__).resolve().parents[1]/'模型/classification_ensemble_model.pkl')
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.suffix.lower()!='.csv' or args.output.exists() or args.output.resolve() in [args.model.resolve(),args.input.resolve()]:
        parser.error('Output must be a new separate CSV file.')
    with args.model.open('rb') as f:model=pickle.load(f)
    data=pd.read_csv(args.input) if args.input.suffix.lower()=='.csv' else pd.read_excel(args.input)
    features=model['feature_names']
    if set(features)-set(data.columns):raise ValueError('Require F1–F8 and IR.')
    x=data[features].apply(pd.to_numeric,errors='raise').to_numpy(float)
    if not len(x) or not np.isfinite(x).all() or (x<0).any() or (x.sum(1)<=0).any():
        raise ValueError('Require finite nonnegative channels and a nonzero vector in every row.')
    scores,labels=infer(model,x)
    if not np.isfinite(scores).all() or ((scores<0)|(scores>1)).any():raise RuntimeError('Invalid model score.')
    data['模型异常评分']=scores;data['分类阈值']=model['threshold'];data['预测标签']=labels
    data['预测状态']=np.where(labels,'异常','正常');data['模型']='UrinaryClassificationEnsemble'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    data.to_csv(args.output,index=False,encoding='utf-8-sig')
    print(f'Classification ensemble: {len(data)} rows; threshold {model["threshold"]:.2f}; output {args.output}')

if __name__=='__main__':main()
