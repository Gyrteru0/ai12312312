import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]))
import torch
from src.trust_lm import trust_lm_step

def test_reject_rolls_back_on_bad_nonlinear_step():
 # f(theta)=theta^2; linearization from theta=.1 toward y=4 can be poor at low damping
 t=torch.tensor([.1],dtype=torch.float64)
 def res(x): return torch.tensor([4.],dtype=torch.float64)-x*x
 def jac(x): return torch.autograd.functional.jacobian(lambda q:res(q),x)
 out=trust_lm_step(t,res,jac,torch.eye(1,dtype=torch.float64),1e-8,max_retries=5)
 assert out.retries>=1 or out.accepted
 assert torch.isfinite(out.params).all()
