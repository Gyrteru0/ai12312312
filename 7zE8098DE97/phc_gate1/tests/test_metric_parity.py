import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]))
import torch
from src.multishell_quotient_forward import Geometry
from src.kernels import SoftTPS
from src.metrics import metric_matrices
from src.gn_solver import primal,dual

def test_primal_dual_and_metric_coordinate_parity():
 torch.manual_seed(3); g=Geometry(3,[.5,1.3],SoftTPS(.1)); p=g.P.shape[1]; q=g.qdim
 # actual Jacobian of a layer evaluated through autograd
 X=torch.randn(7,3,dtype=torch.float64); A=torch.randn(p,1,dtype=torch.float64,requires_grad=True); Z=torch.randn(q,1,dtype=torch.float64,requires_grad=True)
 f=lambda a,z:g.forward_q(X,a,z).reshape(-1)
 J=torch.autograd.functional.jacobian(lambda az:f(az[:p].reshape(p,1),az[p:].reshape(q,1)),torch.cat([A.detach().reshape(-1),Z.detach().reshape(-1)]))
 r=torch.randn(7,dtype=torch.float64); _,M1,M2,Mw=metric_matrices(g)
 d1=primal(J,r,M1,.1); assert torch.max(torch.abs(d1-dual(J,r,M1,.1)))<1e-10
 # Q2/QW: Jw=Jaz diag(I,Khalf), map update back
 T=torch.block_diag(torch.eye(p,dtype=torch.float64),g.Khalf); Jw=J@T
 d2=primal(J,r,M2,.1); dw=primal(Jw,r,Mw,.1)
 assert torch.max(torch.abs(d2-T@dw))<1e-10
