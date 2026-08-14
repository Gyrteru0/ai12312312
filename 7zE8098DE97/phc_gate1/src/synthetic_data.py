from __future__ import annotations
import torch

def make_task(name,n,seed=0,train=5000,val=1000,test=5000,dtype=torch.float64):
    gen=torch.Generator().manual_seed(seed)
    X=torch.randn(train+val+test,n,generator=gen,dtype=dtype)
    if name=='affine':
        a=torch.linspace(.2,1,n,dtype=dtype); y=X@a+.3
    elif name=='smooth_additive':
        y=torch.sin(1.7*X[:,0])+(.5*X[:,1]**2 if n>1 else 0)+(.2*torch.cos(2*X[:,2]) if n>2 else 0)
    elif name=='interaction': y=X[:,0]*X[:,1]
    elif name=='rotated_ridge':
        u=torch.randn(n,generator=gen,dtype=dtype);u=u/torch.linalg.vector_norm(u)
        v=torch.randn(n,generator=gen,dtype=dtype);v=v/torch.linalg.vector_norm(v)
        y=torch.sin(X@u)+.3*(X@v)**2
    elif name=='multiscale': y=torch.sin(X[:,0])+(.3*torch.sin(7*X[:,1]) if n>1 else 0)
    elif name=='negative_control': y=torch.sign(X[:,0]*X[:,1])
    else: raise ValueError(name)
    return (X[:train],y[:train,None]),(X[train:train+val],y[train:train+val,None]),(X[-test:],y[-test:,None])
