from __future__ import annotations
import torch

def primal(J,r,M,alpha): return torch.linalg.solve(J.T@J+alpha*M,J.T@r)
def dual(J,r,M,alpha):
    Minv=torch.linalg.inv(M); q=torch.linalg.solve(J@Minv@J.T+alpha*torch.eye(J.shape[0],dtype=J.dtype,device=J.device),r)
    return Minv@J.T@q
