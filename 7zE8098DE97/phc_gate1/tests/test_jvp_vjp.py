import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]))
import torch
from src.multishell_quotient_forward import Geometry
from src.kernels import SoftTPS

def test_jvp_fd_and_vjp_adjoint():
 torch.manual_seed(4); g=Geometry(2,[.6,1.5,2.1],SoftTPS(.1)); p=g.P.shape[1]; q=g.qdim
 X=torch.randn(5,2,dtype=torch.float64,requires_grad=True); A=torch.randn(p,1,dtype=torch.float64,requires_grad=True); Z=torch.randn(q,1,dtype=torch.float64,requires_grad=True)
 def fun(A,Z,X): return g.forward_q(X,A,Z)
 dA=torch.randn_like(A); dZ=torch.randn_like(Z); dX=torch.randn_like(X)
 _,jvp=torch.autograd.functional.jvp(fun,(A,Z,X),(dA,dZ,dX),create_graph=False)
 eps=1e-6; fd=(fun(A+eps*dA,Z+eps*dZ,X+eps*dX)-fun(A-eps*dA,Z-eps*dZ,X-eps*dX))/(2*eps)
 assert torch.linalg.vector_norm(jvp-fd)/torch.linalg.vector_norm(fd)<1e-7
 v=torch.randn_like(jvp); out=fun(A,Z,X); lhs=(v*jvp).sum(); grads=torch.autograd.grad((v*out).sum(),(A,Z,X)); rhs=(grads[0]*dA).sum()+(grads[1]*dZ).sum()+(grads[2]*dX).sum()
 assert torch.abs(lhs-rhs)<1e-9
