"""Dense references and explicit-block quotient-native PHC forward."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from .multishell_geometry import build_centers,build_polynomial_matrix,build_quotient_block_basis,build_dense_kernel,pairwise_m,block_report
from .kernels import RadialKernel

@dataclass
class Geometry:
    n:int; radii:list; kernel:RadialKernel; dtype:torch.dtype=torch.float64; device:str='cpu'
    def __post_init__(self):
        self.C,self.P,self.Uq=build_quotient_block_basis(self.n,self.radii,self.dtype,self.device)
        self.K=build_dense_kernel(self.C,self.kernel)
        self.PtP=self.P.T@self.P; self.Rp=torch.linalg.solve(self.PtP,self.P.T)
        self.Kq=self.Uq.T@self.K@self.Uq
        self.report=block_report(self.Kq,self.dtype)
        if self.report['status']!='positive': raise ValueError(f"non-positive quotient K: {self.report}")
        e,V=torch.linalg.eigh(self.Kq)
        self.Khalf=(V*torch.sqrt(e))@V.T; self.Kinvhalf=(V*(1/torch.sqrt(e)))@V.T
        self.Kinv=(V*(1/e))@V.T
    @property
    def qdim(self): return self.Uq.shape[1]
    @property
    def N(self): return self.C.shape[0]
    def px(self,X): return torch.cat([torch.ones((X.shape[0],1),dtype=X.dtype,device=X.device),X],1)
    def design_z(self,X):
        Kxc=self.kernel.value_from_squared_distance(pairwise_m(X,self.C))
        PX=self.px(X)
        D=Kxc@self.Uq - PX@self.Rp@self.K@self.Uq
        return D@self.Kinv
    def design_w(self,X):
        Kxc=self.kernel.value_from_squared_distance(pairwise_m(X,self.C)); PX=self.px(X)
        D=Kxc@self.Uq-PX@self.Rp@self.K@self.Uq
        return D@self.Kinvhalf
    def forward_q(self,X,A,Z): return self.px(X)@A+self.design_z(X)@Z
    def forward_w(self,X,A,w): return self.px(X)@A+self.design_w(X)@w
    def y_to_az(self,Y):
        A=self.Rp@Y; Z=self.Uq.T@(Y-self.P@A); return A,Z
    def forward_a0_saddle(self,X,Y):
        # [K P; P^T 0] [lambda;a] = [Y;0]
        N=self.N; p=self.P.shape[1]; o=Y.shape[1]
        S=torch.zeros((N+p,N+p),dtype=self.dtype,device=self.C.device); S[:N,:N]=self.K; S[:N,N:]=self.P; S[N:,:N]=self.P.T
        rhs=torch.cat([Y,torch.zeros((p,o),dtype=self.dtype,device=self.C.device)],0)
        sol=torch.linalg.solve(S,rhs); lam,a=sol[:N],sol[N:]
        Kxc=self.kernel.value_from_squared_distance(pairwise_m(X,self.C))
        return Kxc@lam+self.px(X)@a,lam,a
