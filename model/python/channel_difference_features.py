"""Label-free, within-patient AS7341 contrast features with explicit names."""
import numpy as np
CHANNELS=[f'F{i}' for i in range(1,9)]+['IR']
PAIRS=[(i,j) for i in range(9) for j in range(i+1,9)]
MODES=['diff_raw','diff_log','diff_normalized','diff_share','diff_adjacent']

def features(X,mode):
    X=np.asarray(X,dtype=float);z=np.log1p(X)
    if mode=='diff_raw':d=np.stack([X[:,i]-X[:,j] for i,j in PAIRS],1)
    elif mode=='diff_log':d=np.stack([z[:,i]-z[:,j] for i,j in PAIRS],1)
    elif mode=='diff_normalized':d=np.stack([(X[:,i]-X[:,j])/(X[:,i]+X[:,j]+1.) for i,j in PAIRS],1)
    elif mode=='diff_share':
        share=X/np.maximum(X.sum(1,keepdims=True),1e-12)
        d=np.stack([share[:,i]-share[:,j] for i,j in PAIRS],1)
    elif mode=='diff_adjacent':
        # F1-F8 adjacency only; IR is kept as a separate comparison to visible mean.
        d=np.c_[z[:,:7]-z[:,1:8],z[:,8]-z[:,:8].mean(1)]
    else:raise ValueError(mode)
    return np.c_[z,d]

def names(mode):
    base=[f'log1p({v})' for v in CHANNELS]
    if mode=='diff_adjacent':return base+[f'log1p(F{i})-log1p(F{i+1})' for i in range(1,8)]+['log1p(IR)-mean(log1p(F1..F8))']
    symbols={'diff_raw':lambda a,b:f'{a}-{b}','diff_log':lambda a,b:f'log1p({a})-log1p({b})',
             'diff_normalized':lambda a,b:f'({a}-{b})/({a}+{b}+1)',
             'diff_share':lambda a,b:f'({a}-{b})/sum(F1..F8,IR)'}
    return base+[symbols[mode](CHANNELS[i],CHANNELS[j]) for i,j in PAIRS]
