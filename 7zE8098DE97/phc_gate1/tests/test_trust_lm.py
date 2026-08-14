import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]))
import torch
from src.gn_solver import primal

def test_lm_linear_reduces_loss():
 torch.manual_seed(0); J=torch.randn(10,4,dtype=torch.float64); r=torch.randn(10,dtype=torch.float64); M=torch.eye(4,dtype=torch.float64)
 d=primal(J,r,M,.1); assert .5*torch.sum((r-J@d)**2)<.5*torch.sum(r*r)
