"""Predict with MA auxiliary repair models."""
import argparse,pickle
from pathlib import Path
import numpy as np,pandas as pd
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'.model_deps'))
from repair_ma_svr import infer
from optimize_f1 import FEATURES
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists() or a.output.suffix.lower()!='.csv' or a.output.resolve() in [a.model.resolve(),a.input.resolve()]:p.error('Output must be a new separate CSV')
 df=pd.read_csv(a.input) if a.input.suffix.lower()=='.csv' else pd.read_excel(a.input)
 if not set(FEATURES)<=set(df.columns):raise ValueError('F1-F8 and IR required')
 X=df[FEATURES].apply(pd.to_numeric,errors='raise').to_numpy(float)
 if not len(X) or not np.isfinite(X).all() or (X<0).any() or (X.sum(1)<=0).any() or (X[:,:8].sum(1)<=0).any():raise ValueError('Nonnegative finite channels with positive total required')
 s=pickle.load(a.model.open('rb'));score,pred=infer(s,X);df['模型异常评分']=score;df['分类阈值']=s['threshold'];df['预测标签']=pred;df['预测状态']=np.where(pred,'异常','正常');a.output.parent.mkdir(parents=True,exist_ok=True);df.to_csv(a.output,index=False,encoding='utf-8-sig');print(len(df),'rows',a.output)
if __name__=='__main__':main()
