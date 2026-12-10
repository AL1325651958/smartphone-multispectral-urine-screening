"""Extend the paired benchmark to 30 architecture families / 50 configurations."""
import torch
from torch import nn
import benchmark_deep30 as b

EXTRA = ['Highway','GLU','SELU','SIREN','DeepRBF','DeepFM','NFM','AutoInt',
    'BiGRU','BiLSTM','VanillaRNN','TCN','SeparableCNN','DilatedCNN','InceptionCNN',
    'CNNGRU','CNNLSTM','TransformerCLS','AttentionPool','AutoencoderClassifier']

def configurations():
    base=b.original_configurations()
    return base+[dict(id=f'{31+i:02d}_{f}_1',family=f,width=32,depth=2,dropout=.1) for i,f in enumerate(EXTRA)]

class Sin(nn.Module):
    def forward(self,x):return torch.sin(x)

class FamilyModel(b.DeepModel):
    def __init__(self,cfg):
        if cfg['family'] not in EXTRA:
            super().__init__(cfg);return
        nn.Module.__init__(self);self.cfg=cfg;self.family=cfg['family'];w=cfg['width'];d=cfg['depth'];f=self.family
        if f in ['Highway','GLU','SELU','SIREN','DeepRBF']:
            self.input=nn.Linear(9,w)
            if f=='Highway':
                self.transforms=nn.ModuleList([nn.Linear(w,w) for _ in range(d)])
                self.gates=nn.ModuleList([nn.Linear(w,w) for _ in range(d)])
                for gate in self.gates:nn.init.constant_(gate.bias,-1.)
            elif f=='GLU':self.blocks=nn.Sequential(*[nn.Sequential(nn.Linear(w,2*w),nn.GLU(),nn.Dropout(.1)) for _ in range(d)])
            elif f=='SELU':
                self.blocks=nn.Sequential(*[nn.Sequential(nn.Linear(w,w),nn.SELU(),nn.AlphaDropout(.1)) for _ in range(d)])
            elif f=='SIREN':self.blocks=nn.Sequential(*[nn.Sequential(nn.Linear(w,w),Sin()) for _ in range(d)])
            else:
                self.centers=nn.Parameter(torch.randn(w,w)*.2);self.log_scale=nn.Parameter(torch.zeros(w))
                self.blocks=nn.Sequential(nn.Linear(w,w),nn.GELU(),nn.Linear(w,w),nn.GELU())
            self.head=nn.Linear(w,1)
        elif f in ['DeepFM','NFM','AutoInt','AttentionPool']:
            self.value=nn.Parameter(torch.randn(9,w)*.1);self.offset=nn.Parameter(torch.randn(9,w)*.03)
            self.wide=nn.Linear(9,1)
            self.deep=nn.Sequential(nn.Linear(9,w),nn.ReLU(),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,1))
            if f=='AutoInt':
                self.attn=nn.ModuleList([nn.MultiheadAttention(w,4,dropout=.1,batch_first=True) for _ in range(d)])
                self.norms=nn.ModuleList([nn.LayerNorm(w) for _ in range(d)])
                self.head=nn.Linear(9*w,1)
            elif f=='AttentionPool':
                self.token_net=nn.Sequential(nn.Linear(w,w),nn.GELU(),nn.Linear(w,w),nn.GELU())
                self.attention=nn.Linear(w,1);self.head=nn.Linear(w,1)
            elif f=='NFM':self.head=nn.Sequential(nn.Linear(w,w),nn.ReLU(),nn.Dropout(.1),nn.Linear(w,w),nn.ReLU(),nn.Linear(w,1))
        elif f in ['BiGRU','BiLSTM','VanillaRNN']:
            kind={'BiGRU':nn.GRU,'BiLSTM':nn.LSTM,'VanillaRNN':nn.RNN}[f]
            self.rnn=kind(1,w,num_layers=d,batch_first=True,dropout=.1,bidirectional=f!='VanillaRNN')
            self.head=nn.Linear(9*w*(2 if f!='VanillaRNN' else 1),1)
        elif f in ['TCN','SeparableCNN','DilatedCNN','InceptionCNN','CNNGRU','CNNLSTM']:
            if f=='TCN':
                self.input=nn.Conv1d(1,w,1)
                self.blocks=nn.ModuleList([nn.Sequential(nn.Conv1d(w,w,3,padding=2*(2**i),dilation=2**i),nn.GELU(),nn.Dropout(.1)) for i in range(d)])
            elif f=='SeparableCNN':
                self.conv=nn.Sequential(nn.Conv1d(1,w,1),nn.GELU(),nn.Conv1d(w,w,3,padding=1,groups=w),nn.Conv1d(w,w,1),nn.GELU(),nn.Conv1d(w,w,3,padding=1,groups=w),nn.Conv1d(w,w,1),nn.GELU())
            elif f=='DilatedCNN':self.conv=nn.Sequential(nn.Conv1d(1,w,3,padding=1),nn.GELU(),nn.Conv1d(w,w,3,padding=2,dilation=2),nn.GELU(),nn.Conv1d(w,w,3,padding=4,dilation=4),nn.GELU())
            elif f=='InceptionCNN':
                self.branches=nn.ModuleList([nn.Conv1d(1,w,k,padding=k//2) for k in [1,3,5]])
                self.conv=nn.Sequential(nn.Conv1d(w*3,w,1),nn.GELU(),nn.Conv1d(w,w,3,padding=1),nn.GELU())
            else:
                self.conv=nn.Sequential(nn.Conv1d(1,w,3,padding=1),nn.GELU(),nn.Conv1d(w,w,3,padding=1),nn.GELU())
                self.rnn=(nn.GRU if f=='CNNGRU' else nn.LSTM)(w,w,num_layers=2,batch_first=True,dropout=.1)
            self.head=nn.Linear(w*9,1)
        elif f=='TransformerCLS':
            self.embed=nn.Linear(1,w);self.pos=nn.Parameter(torch.randn(1,10,w)*.02);self.cls=nn.Parameter(torch.randn(1,1,w)*.02)
            layer=nn.TransformerEncoderLayer(w,4,w*2,.1,batch_first=True,activation='gelu')
            self.encoder=nn.TransformerEncoder(layer,d,enable_nested_tensor=False);self.head=nn.Linear(w,1)
        elif f=='AutoencoderClassifier':
            self.encoder=nn.Sequential(nn.Linear(9,w),nn.ReLU(),nn.Linear(w,8),nn.ReLU())
            self.decoder=nn.Sequential(nn.Linear(8,w),nn.ReLU(),nn.Linear(w,9))
            self.head=nn.Sequential(nn.Linear(8,16),nn.ReLU(),nn.Linear(16,1))

    def auxiliary_loss(self,x):
        if self.family=='AutoencoderClassifier':return .1*((self.decoder(self.encoder(x))-x)**2).mean()
        return x.new_tensor(0.)

    def forward(self,x):
        f=self.family
        if f not in EXTRA:return super().forward(x)
        if f in ['Highway','GLU','SELU','SIREN','DeepRBF']:
            h=self.input(x)
            if f=='Highway':
                for transform,gate in zip(self.transforms,self.gates):
                    g=torch.sigmoid(gate(h));h=g*torch.relu(transform(h))+(1-g)*h
            elif f=='DeepRBF':
                h=torch.exp(-((h[:,None,:]-self.centers[None,:,:])**2).mean(-1)*self.log_scale.exp());h=self.blocks(h)
            else:h=self.blocks(h)
            out=self.head(h)
        elif f in ['DeepFM','NFM','AutoInt','AttentionPool']:
            tokens=x.unsqueeze(-1)*self.value+self.offset
            if f in ['DeepFM','NFM']:
                interaction=.5*(tokens.sum(1)**2-(tokens**2).sum(1))
                out=self.wide(x)+ (self.deep(x)+interaction.sum(1,keepdim=True) if f=='DeepFM' else self.head(interaction))
            elif f=='AutoInt':
                for attn,norm in zip(self.attn,self.norms):tokens=norm(tokens+attn(tokens,tokens,tokens,need_weights=False)[0])
                out=self.head(tokens.flatten(1))+self.deep(x)
            else:
                tokens=self.token_net(tokens);weights=torch.softmax(self.attention(tokens),1);out=self.head((tokens*weights).sum(1))
        elif f in ['BiGRU','BiLSTM','VanillaRNN']:out=self.head(self.rnn(x.unsqueeze(-1))[0].flatten(1))
        elif f in ['TCN','SeparableCNN','DilatedCNN','InceptionCNN','CNNGRU','CNNLSTM']:
            h=x.unsqueeze(1)
            if f=='TCN':
                h=self.input(h)
                for block in self.blocks:h=h+block(h)[:,:,:9]
            elif f=='InceptionCNN':h=self.conv(torch.cat([torch.relu(branch(h)) for branch in self.branches],1))
            else:h=self.conv(h)
            if f in ['CNNGRU','CNNLSTM']:h=self.rnn(h.transpose(1,2))[0]
            out=self.head(h.flatten(1))
        elif f=='TransformerCLS':
            h=torch.cat([self.cls.expand(x.shape[0],-1,-1),self.embed(x.unsqueeze(-1))],1)+self.pos
            out=self.head(self.encoder(h)[:,0])
        else:out=self.head(self.encoder(x))
        return out.squeeze(1)

if __name__=='__main__':
    b.original_configurations=b.configurations;b.configurations=configurations;b.DeepModel=FamilyModel
    b.main()
