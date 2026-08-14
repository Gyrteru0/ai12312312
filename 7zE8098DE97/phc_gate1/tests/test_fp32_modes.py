import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]))
import torch
from src.multishell_quotient_forward import Geometry
from src.kernels import TPS,SoftTPS,Gaussian

def test_fp32_diagnostics_are_finite_and_close():
 cases=[(TPS(),[.5,1.,1.5,2.]),(SoftTPS(.1),[.5,1.,1.5,2.]),(Gaussian(),[.5,.7,.9,1.1])]
 for ker,r in cases:
  g64=Geometry(5,r,ker,torch.float64)
  try: g32=Geometry(5,r,ker,torch.float32)
  except ValueError:
   # Near-singular fp32 modes must be rejected, not silently floored.
   assert ker.name == 'Gaussian'; continue
  X=torch.randn(13,5,dtype=torch.float64);Y=torch.randn(g64.N,2,dtype=torch.float64)
  a,z=g64.y_to_az(Y); f64=g64.forward_q(X,a,z)
  a32,z32=g32.y_to_az(Y.float());f32=g32.forward_q(X.float(),a32,z32).double()
  assert torch.isfinite(f32).all(); assert torch.linalg.vector_norm(f64-f32)/torch.linalg.vector_norm(f64)<3e-4
