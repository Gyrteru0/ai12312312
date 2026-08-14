"""Transactional trust-region Levenberg--Marquardt for dense Gate-1 references."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from .gn_solver import dual, primal

@dataclass
class LMResult:
    params: torch.Tensor; alpha: float; accepted: bool; retries: int
    loss_before: float; predicted_loss: float; trial_loss: float; rho: float

def trust_lm_step(params, residual_fn, jacobian_fn, metric, alpha, max_retries=8):
    """One transactional LM step. residual_fn(theta) returns y - f(theta)."""
    theta0=params.detach().clone()
    r=residual_fn(theta0); loss0=.5*torch.sum(r*r)
    J=jacobian_fn(theta0)
    current=float(alpha)
    for retry in range(max_retries+1):
        delta=primal(J,r,metric,current) if J.shape[1] <= J.shape[0] else dual(J,r,metric,current)
        pred_r=r-J@delta; pred=.5*torch.sum(pred_r*pred_r)
        trial=theta0+delta
        trial_r=residual_fn(trial); trial_loss=.5*torch.sum(trial_r*trial_r)
        denom=loss0-pred
        rho=float((loss0-trial_loss)/denom) if float(denom)>0 and torch.isfinite(trial_loss) else float('-inf')
        if torch.isfinite(trial_loss) and rho>=.10:
            next_alpha=current/2 if rho>.75 else current
            return LMResult(trial,next_alpha,True,retry,float(loss0),float(pred),float(trial_loss),rho)
        current*=4
    return LMResult(theta0,current,False,max_retries,float(loss0),float(pred),float(trial_loss),rho)
