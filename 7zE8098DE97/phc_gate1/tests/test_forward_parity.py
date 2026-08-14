import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]))
import torch, pytest
from src.multishell_quotient_forward import Geometry
from src.kernels import TPS,Gaussian,Matern32,SoftTPS

@pytest.mark.parametrize('kernel',[TPS(),Gaussian(),Matern32(),SoftTPS(.1)])
@pytest.mark.parametrize('n,A',[ (2,1),(3,2),(5,4)])
def test_forward_parity(kernel,n,A):
 torch.manual_seed(1); g=Geometry(n,[.5+i/(max(A-1,1))*1.5 for i in range(A)],kernel)
 Y=torch.randn(g.N,3,dtype=torch.float64); X=torch.randn(11,n,dtype=torch.float64)
 a,z=g.y_to_az(Y); fw=g.forward_q(X,a,z); fa,lam,asaddle=g.forward_a0_saddle(X,Y)
 assert torch.max(torch.abs(fw-fa))<1e-10
 w=g.Kinvhalf@z
 assert torch.max(torch.abs(g.forward_q(X,a,z)-g.forward_w(X,a,w)))<1e-10
 # nodal reproduction
 assert torch.max(torch.abs(g.forward_q(g.C,a,z)-Y))<1e-10
