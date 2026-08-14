"""Differentiable radial kernels. Distances are squared distances m >= 0."""
from __future__ import annotations
from dataclasses import dataclass
import torch

class RadialKernel:
    name: str = "base"
    def value_from_squared_distance(self, m: torch.Tensor) -> torch.Tensor: raise NotImplementedError
    def dvalue_dm(self, m: torch.Tensor) -> torch.Tensor: raise NotImplementedError

@dataclass(frozen=True)
class TPS(RadialKernel):
    name: str = "TPS"
    def value_from_squared_distance(self, m):
        # exact continuous extension: 0 log 0 := 0
        return torch.where(m > 0, 0.5 * m * torch.log(m), torch.zeros_like(m))
    def dvalue_dm(self, m):
        # There is no finite mathematical limit at m=0. This value is never
        # used for FD tests at centers; input_gradient handles its product limit.
        tiny = torch.finfo(m.dtype).tiny
        return 0.5 * (torch.log(torch.clamp_min(m, tiny)) + 1.0)

@dataclass(frozen=True)
class Gaussian(RadialKernel):
    lengthscale: float = 1.0
    name: str = "Gaussian"
    def value_from_squared_distance(self, m): return torch.exp(-m/(self.lengthscale**2))
    def dvalue_dm(self, m): return -self.value_from_squared_distance(m)/(self.lengthscale**2)

@dataclass(frozen=True)
class Matern32(RadialKernel):
    lengthscale: float = 1.0
    name: str = "Matern32"
    def _a(self): return 3.0**0.5/self.lengthscale
    def value_from_squared_distance(self, m):
        r = torch.sqrt(torch.clamp_min(m, 0))
        a = self._a()
        return (1+a*r)*torch.exp(-a*r)
    def dvalue_dm(self, m):
        # limit at m=0 exists and equals -a^2/2
        a = self._a(); r = torch.sqrt(torch.clamp_min(m, 0))
        return -0.5*a*a*torch.exp(-a*r)

@dataclass(frozen=True)
class SoftTPS(RadialKernel):
    epsilon: float = 0.1
    name: str = "SoftTPS"
    def value_from_squared_distance(self, m):
        q = m + self.epsilon**2
        return 0.5*q*torch.log(q)
    def dvalue_dm(self, m):
        q = m + self.epsilon**2
        return 0.5*(torch.log(q)+1.0)
