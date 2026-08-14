import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]))
from src.multishell_quotient_forward import Geometry
from src.kernels import TPS
import torch

def test_shapes_orthogonality():
 g=Geometry(3,[.5,1.2],TPS())
 assert g.Uq.shape==(13,9)
 assert torch.allclose(g.Uq.T@g.Uq,torch.eye(9,dtype=torch.float64),atol=1e-12)
 assert torch.max(torch.abs(g.P.T@g.Uq))<1e-12
