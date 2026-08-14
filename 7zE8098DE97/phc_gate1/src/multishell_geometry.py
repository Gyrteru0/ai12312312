"""Torch geometry and quotient bases for C={0} union shells {+-s_a e_i}."""
from __future__ import annotations
import torch
from .kernels import RadialKernel

def build_centers(n, radii, dtype=torch.float64, device='cpu'):
    r = torch.as_tensor(radii, dtype=dtype, device=device)
    rows=[torch.zeros(n, dtype=dtype, device=device)]
    eye=torch.eye(n, dtype=dtype, device=device)
    for s in r:
        for i in range(n):
            rows.extend([s*eye[i], -s*eye[i]])
    return torch.stack(rows)

def build_polynomial_matrix(C):
    return torch.cat([torch.ones((C.shape[0],1), dtype=C.dtype, device=C.device), C], dim=1)

def pairwise_m(X,C):
    return ((X[:,None,:]-C[None,:,:])**2).sum(-1)

def build_dense_kernel(C,kernel:RadialKernel): return kernel.value_from_squared_distance(pairwise_m(C,C))

def null_basis(v):
    """Orthonormal columns spanning null(v^T), deterministic QR."""
    v=v/torch.linalg.vector_norm(v)
    # full QR of projector: last dim-1 columns from eigenvectors is robust
    P=torch.eye(v.numel(),dtype=v.dtype,device=v.device)-torch.outer(v,v)
    eig,U=torch.linalg.eigh(P)
    return U[:, eig>0.5]

def build_quotient_block_basis(n,radii,dtype=torch.float64,device='cpu'):
    """Nodal Uq in B_n block order; dimensions exactly 2*n*A-n."""
    C=build_centers(n,radii,dtype,device); N=C.shape[0]; A=len(radii)
    cols=[]
    # odd: per coordinate, shell combinations orthogonal to radii
    Qs=null_basis(torch.as_tensor(radii,dtype=dtype,device=device)) if A>1 else torch.empty((1,0),dtype=dtype,device=device)
    for i in range(n):
        raw=[]
        for a in range(A):
            v=torch.zeros(N,dtype=dtype,device=device); base=1+2*n*a+2*i
            v[base]=2**-0.5; v[base+1]=-2**-0.5; raw.append(v)
        if A>1: cols.extend([torch.stack(raw,1)@Qs[:,j] for j in range(A-1)])
    # even contrasts, contrast-major
    if n>1:
        V=null_basis(torch.ones(n,dtype=dtype,device=device))
        for q in range(n-1):
            for a in range(A):
                v=torch.zeros(N,dtype=dtype,device=device)
                for i in range(n):
                    base=1+2*n*a+2*i; v[base]=V[i,q]/2**0.5; v[base+1]=V[i,q]/2**0.5
                cols.append(v)
    # trivial minus constant
    raw=[]
    apex=torch.zeros(N,dtype=dtype,device=device); apex[0]=1; raw.append(apex)
    for a in range(A):
        v=torch.zeros(N,dtype=dtype,device=device); v[1+2*n*a:1+2*n*(a+1)]=1/(2*n)**0.5; raw.append(v)
    const=torch.cat([torch.ones(1,dtype=dtype,device=device), torch.full((A,), (2*n)**0.5,dtype=dtype,device=device)])
    Qt=null_basis(const)
    R=torch.stack(raw,1)
    cols.extend([R@Qt[:,j] for j in range(A)])
    U=torch.stack(cols,1) if cols else torch.empty((N,0),dtype=dtype,device=device)
    P=build_polynomial_matrix(C)
    return C,P,U

def block_report(Kq,dtype):
    ev=torch.linalg.eigvalsh(Kq); norm=max(float(torch.linalg.matrix_norm(Kq,ord=2)),1.)
    tau=100*torch.finfo(dtype).eps*norm
    lo,hi=float(ev[0]),float(ev[-1])
    status='positive' if lo>tau else ('negative' if lo < -tau else 'numerically_zero')
    return {'lambda_min':lo,'lambda_max':hi,'condition':float('inf') if lo<=0 else hi/lo,'trace':float(torch.trace(Kq)), 'logdet':float(torch.log(ev).sum()) if lo>0 else float('nan'),'tau':tau,'status':status,'jitter':0.0}
