"""Small-sample tabular neural networks. Local implementations, no pretrained weights."""
import torch
from torch import nn
import torch.nn.functional as F

class Residual(nn.Module):
    def __init__(self,w,drop):
        super().__init__()
        self.block=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,2*w),nn.GELU(),nn.Dropout(drop),nn.Linear(2*w,w),nn.Dropout(drop))
    def forward(self,x):return x+self.block(x)

class SplineLayer(nn.Module):
    """Cubic B-spline edge functions on a fixed grid; linear residual branch."""
    def __init__(self,ni,no,basis='spline'):
        super().__init__();self.basis=basis;self.linear=nn.Linear(ni,no)
        self.register_buffer('grid',torch.linspace(-6,6,17))
        self.register_buffer('centers',torch.linspace(-3,3,9))
        self.coeff=nn.Parameter(torch.randn(no,ni,13 if basis=='spline' else 9)*.02)
    def forward(self,x):
        if self.basis=='rbf':b=torch.exp(-((x.unsqueeze(-1)-self.centers)/.75)**2)
        else:
            x=x.clamp(-3.74,3.74).unsqueeze(-1);g=self.grid
            b=((x>=g[:-1])&(x<g[1:])).to(x.dtype)
            for degree in range(1,4):
                n=len(g)-degree-1
                b=(x-g[:n])/(g[degree:degree+n]-g[:n])*b[...,:n]+(g[degree+1:degree+n+1]-x)/(g[degree+1:degree+n+1]-g[1:n+1])*b[...,1:n+1]
        return self.linear(F.silu(x.squeeze(-1) if self.basis=='spline' else x))+torch.einsum('nik,oik->no',b,self.coeff)

class SoftOblivious(nn.Module):
    """NODE-inspired ensemble of differentiable oblivious trees (sigmoid gates)."""
    def __init__(self,ni,w,depth):
        super().__init__();self.trees=16;self.depth=depth
        self.selection=nn.Parameter(torch.randn(self.trees,depth,ni)*.1)
        self.threshold=nn.Parameter(torch.zeros(self.trees,depth))
        self.logscale=nn.Parameter(torch.zeros(self.trees,depth))
        self.responses=nn.Parameter(torch.randn(self.trees,2**depth,w)*.05)
        self.register_buffer('bits',torch.tensor([[((i>>j)&1) for j in range(depth)] for i in range(2**depth)],dtype=torch.float32))
    def forward(self,x):
        selected=torch.einsum('ni,tdi->ntd',x,self.selection.softmax(-1))
        gates=torch.sigmoid((selected-self.threshold)*self.logscale.exp().clamp(max=10))
        path=(gates.unsqueeze(2)*self.bits+(1-gates.unsqueeze(2))*(1-self.bits)).prod(-1)
        return torch.einsum('ntl,tlw->nw',path,self.responses)/self.trees

class AttentiveStep(nn.Module):
    def __init__(self,ni,w):
        super().__init__();self.mask=nn.Linear(w,ni);self.feat=nn.Sequential(nn.Linear(ni,w*2),nn.LayerNorm(w*2));self.w=w
    def forward(self,x,h,prior):
        mask=(self.mask(h)+torch.log(prior.clamp(min=1e-4))).softmax(-1)
        z=self.feat(x*mask);a,g=z.chunk(2,-1);h=a*torch.sigmoid(g)
        return h,prior*(1.5-mask),mask

class Network(nn.Module):
    def __init__(self,c,ni):
        super().__init__();self.c=c;kind=c['family'];w=c['width'];d=c['depth'];drop=c['dropout'];self.ni=ni
        self.input=nn.Linear(ni,w)
        if kind=='RetrievalAttention':
            self.blocks=nn.Sequential(*[Residual(w,drop) for _ in range(d)])
            self.query=nn.Linear(w,w,bias=False);self.key=nn.Linear(w,w,bias=False);self.value=nn.Linear(w,w)
            self.label_embedding=nn.Embedding(2,w);self.fuse=nn.Linear(w*2,w)
            self.register_buffer('memory_x',torch.zeros(0,ni));self.register_buffer('memory_y',torch.zeros(0,dtype=torch.long))
        elif kind=='FTTransformer':
            self.token_weight=nn.Parameter(torch.randn(ni,w)*.1);self.token_bias=nn.Parameter(torch.zeros(ni,w));self.cls=nn.Parameter(torch.zeros(1,1,w))
            layer=nn.TransformerEncoderLayer(w,4,2*w,dropout=drop,activation='gelu',batch_first=True,norm_first=True)
            self.encoder=nn.TransformerEncoder(layer,d,enable_nested_tensor=False)
        elif kind in ['SplineKAN','RBFKAN']:
            self.layers=nn.ModuleList([SplineLayer(ni if i==0 else w,w,'spline' if kind=='SplineKAN' else 'rbf') for i in range(d)])
            self.norms=nn.ModuleList([nn.LayerNorm(w) for _ in range(d)]);self.dropout=nn.Dropout(drop)
        elif kind=='SoftNODE':
            self.tree=SoftOblivious(ni,w,4);self.blocks=nn.Sequential(*[Residual(w,drop) for _ in range(d)])
        elif kind=='AttentiveSteps':
            self.steps=nn.ModuleList([AttentiveStep(ni,w) for _ in range(d)])
        elif kind=='GatedCross':
            self.cross=nn.ModuleList([nn.Linear(ni,ni) for _ in range(d)]);self.gates=nn.ModuleList([nn.Linear(ni,ni) for _ in range(d)])
            self.deep=nn.Sequential(*[Residual(w,drop) for _ in range(d)]);self.fuse=nn.Linear(w+ni,w)
        elif kind=='ConvAttention':
            self.conv=nn.Conv1d(1,w,1)
            self.convs=nn.ModuleList([nn.Sequential(nn.Conv1d(w,w,3,padding=1,groups=w),nn.Conv1d(w,w,1),nn.GELU(),nn.Dropout(drop)) for _ in range(d)])
            self.attn=nn.MultiheadAttention(w,4,dropout=drop,batch_first=True)
            self.norm=nn.LayerNorm(w)
        elif kind=='PreNormResNet':self.blocks=nn.Sequential(*[Residual(w,drop) for _ in range(d)])
        else:raise ValueError(kind)
        self.head=nn.Sequential(nn.LayerNorm(w),nn.Linear(w,1));self.aux=nn.Linear(w,1);self.decoder=nn.Linear(w,ni)
    def set_memory(self,x,y):
        self.memory_x=x.detach().clone();self.memory_y=y.detach().clone().long()
    def encode(self,x):
        f=self.c['family']
        if f=='RetrievalAttention':
            # Training excludes each query's own label. Validation/inference memories
            # contain only the current fit's supplied training patients.
            h=self.blocks(self.input(x));ref=self.blocks(self.input(self.memory_x))
            with torch.no_grad():
                distance=torch.cdist(x,self.memory_x).square()
                if self.training:
                    assert len(x)==len(self.memory_x)
                    distance.fill_diagonal_(float('inf'))
                k=min(self.c['neighbors'],len(self.memory_x)-1)
                d,indices=distance.topk(k,largest=False)
                scale=d[:,-1:].clamp(min=1e-6)
            keys=self.key(ref)[indices];q=self.query(h).unsqueeze(1)
            content=(F.normalize(q,dim=-1)*F.normalize(keys,dim=-1)).sum(-1)
            attention=(-self.c['retrieval_gamma']*d/scale+.5*content).softmax(1)
            values=self.value(ref)[indices]+self.label_embedding(self.memory_y[indices])
            retrieved=(values*attention.unsqueeze(-1)).sum(1)
            return self.fuse(torch.cat([h,retrieved],-1))
        if f=='FTTransformer':
            tokens=x.unsqueeze(-1)*self.token_weight+self.token_bias
            return self.encoder(torch.cat([self.cls.expand(len(x),-1,-1),tokens],1))[:,0]
        if f in ['SplineKAN','RBFKAN']:
            h=x
            for layer,norm in zip(self.layers,self.norms):h=self.dropout(norm(layer(h)))
            return h
        if f=='SoftNODE':return self.blocks(self.tree(x))
        if f=='AttentiveSteps':
            h=torch.tanh(self.input(x));prior=torch.ones_like(x);hs=[]
            for step in self.steps:h,prior,mask=step(x,h,prior);hs.append(F.relu(h))
            return torch.stack(hs).mean(0)
        if f=='GatedCross':
            z=x
            for layer,gate in zip(self.cross,self.gates):z=z+x*layer(z)*torch.sigmoid(gate(z))
            return self.fuse(torch.cat([z,self.deep(self.input(x))],1))
        if f=='ConvAttention':
            h=self.conv(x.unsqueeze(1))
            for conv in self.convs:h=h+conv(h)
            h=h.transpose(1,2);a,_=self.attn(h,h,h,need_weights=False)
            return self.norm(h+a).mean(1)
        return self.blocks(self.input(x))
    def forward(self,x):return self.head(self.encode(x)).squeeze(-1)

def contrastive(h,y,temperature=.2):
    h=F.normalize(h,dim=-1);sim=h@h.T/temperature
    eye=torch.eye(len(h),dtype=torch.bool,device=h.device)
    sim=sim.masked_fill(eye,-1e4)
    positives=(y[:,None]==y[None,:])&~eye
    logs=sim-torch.logsumexp(sim,dim=1,keepdim=True)
    return -((logs*positives).sum(1)/positives.sum(1).clamp(min=1)).mean()
