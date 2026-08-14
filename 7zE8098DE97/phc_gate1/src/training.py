from __future__ import annotations
import torch
from .metrics import metric_matrices
from .trust_lm import trust_lm_step

def pack(A,Z): return torch.cat([A.reshape(-1),Z.reshape(-1)])
def unpack(t,p,q,m): return t[:p*m].reshape(p,m),t[p*m:].reshape(q,m)
def _jac(fn,theta):
    J=torch.autograd.functional.jacobian(fn,theta)
    return J.reshape(-1, theta.numel())

def train_one_layer(g,parameterization,X,y,Xv,yv,steps=12,alpha=.1,seed=0):
    """Dense reference training. A0 is genuinely nodal/saddle; Q1,Q2 are az."""
    torch.manual_seed(seed); p=g.P.shape[1];q=g.qdim;m=y.shape[1]
    _,M1,M2,Mw=metric_matrices(g)
    history=[]
    if parameterization=='A0':
        theta=(torch.randn((g.N,m),dtype=g.dtype)*.05).reshape(-1); metric=torch.eye(g.N*m,dtype=g.dtype)
        def pred(t,X0): return g.forward_a0_saddle(X0,t.reshape(g.N,m))[0]
        def flatpred(t): return pred(t,X).reshape(-1)
    else:
        # fixed seeded Y makes A0/Q1/Q2/QW start from exactly one function.
        Y0=torch.randn((g.N,m),dtype=g.dtype)*.05; A,Z=g.y_to_az(Y0)
        if parameterization == 'QW':
            theta=pack(A,g.Kinvhalf@Z); metric=Mw
            def pred(t,X0): return g.forward_w(X0,*unpack(t,p,q,m))
        else:
            theta=pack(A,Z); metric=M1 if parameterization=='Q1' else M2
            def pred(t,X0): return g.forward_q(X0,*unpack(t,p,q,m))
        def flatpred(t): return pred(t,X).reshape(-1)
    for step in range(steps):
        def res(t): return (y-pred(t,X)).reshape(-1)
        def jac(t): return _jac(flatpred,t)
        out=trust_lm_step(theta,res,jac,metric,alpha);theta,alpha=out.params,out.alpha
        with torch.no_grad():
            tr=torch.mean((pred(theta,X)-y)**2).sqrt(); va=torch.mean((pred(theta,Xv)-yv)**2).sqrt()
        history.append({'step':step,'train_rmse':float(tr),'val_rmse':float(va),'accepted':out.accepted,'rho':out.rho,'alpha':alpha,'retries':out.retries,'loss_before':out.loss_before,'predicted_loss':out.predicted_loss,'trial_loss':out.trial_loss})
    return theta,history,pred
