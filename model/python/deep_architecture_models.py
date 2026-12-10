"""Depth-aware extensions; depth is a block count, not total affine layers."""
import torch
from torch import nn
from benchmark_deep50 import FamilyModel as LegacyModel, EXTRA

def mlp(n,w,d,drop,out=1):
    layers=[]
    for _ in range(d):
        layers += [nn.Linear(n,w),nn.GELU(),nn.Dropout(drop)];n=w
    return nn.Sequential(*layers,nn.Linear(n,out))

class FamilyModel(LegacyModel):
    def __init__(self,c):
        super().__init__(c)
        f,w,d,drop=c['family'],c['width'],c['depth'],c['dropout']
        if f=='DeepRBF':self.blocks=mlp(w,w,d,drop,out=w)
        elif f=='DeepFM':self.deep=mlp(9,w,d,drop)
        elif f=='NFM':self.head=mlp(w,w,d,drop)
        elif f=='AutoInt':self.deep=mlp(9,w,d,drop)
        elif f=='AttentionPool':self.token_net=mlp(w,w,d,drop,out=w)
        elif f in ['SeparableCNN','DilatedCNN']:
            layers=[nn.Conv1d(1,w,1),nn.GELU()]
            for i in range(d):
                if f=='SeparableCNN':layers += [nn.Conv1d(w,w,3,padding=1,groups=w),nn.Conv1d(w,w,1)]
                else:
                    dilation=2**(i%3);layers += [nn.Conv1d(w,w,3,padding=dilation,dilation=dilation)]
                layers += [nn.GELU(),nn.Dropout(drop)]
            self.conv=nn.Sequential(*layers)
        elif f=='InceptionCNN':
            self.conv=nn.Sequential(nn.Conv1d(w*3,w,1),nn.GELU(),*[m for _ in range(d) for m in (nn.Conv1d(w,w,3,padding=1),nn.GELU(),nn.Dropout(drop))])
        elif f in ['CNNGRU','CNNLSTM']:
            self.conv=nn.Sequential(nn.Conv1d(1,w,3,padding=1),nn.GELU())
            self.rnn=(nn.GRU if f=='CNNGRU' else nn.LSTM)(w,w,num_layers=d,batch_first=True,dropout=drop)
        elif f=='AutoencoderClassifier':
            self.encoder=mlp(9,w,d,drop,out=8)
            self.decoder=mlp(8,w,d,drop,out=9)
            self.head=nn.Sequential(nn.Linear(8,16),nn.GELU(),nn.Linear(16,1))
        elif f=='TCN':
            # Nine unordered feature tokens: bound receptive field and memory.
            self.blocks=nn.ModuleList([nn.Sequential(nn.Conv1d(w,w,3,padding=2**(i%3),dilation=2**(i%3)),nn.GELU(),nn.Dropout(drop)) for i in range(d)])

    def forward(self,x):
        if self.family=='TCN':
            h=self.input(x.unsqueeze(1))
            for block in self.blocks:h=h+block(h)
            return self.head(h.flatten(1)).squeeze(1)
        return super().forward(x)
