from __future__ import annotations
import torch

def metric_matrices(g,eta_affine=1.0):
    p=g.P.shape[1]; q=g.qdim; dtype=g.dtype; dev=g.C.device
    M0=torch.eye(g.N,dtype=dtype,device=dev)
    M1=torch.zeros((p+q,p+q),dtype=dtype,device=dev); M1[:p,:p]=g.PtP; M1[p:,p:]=torch.eye(q,dtype=dtype,device=dev)
    M2=torch.zeros_like(M1); M2[:p,:p]=eta_affine*g.PtP; M2[p:,p:]=g.Kinv
    Mw=torch.zeros_like(M1); Mw[:p,:p]=eta_affine*g.PtP; Mw[p:,p:]=torch.eye(q,dtype=dtype,device=dev)
    return M0,M1,M2,Mw
