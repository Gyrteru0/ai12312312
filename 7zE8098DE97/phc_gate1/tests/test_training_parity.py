import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]))
import torch
from src.kernels import SoftTPS
from src.multishell_quotient_forward import Geometry
from src.synthetic_data import make_task
from src.training import train_one_layer

def test_a0_q1_training_curves_and_trial_functions_match():
 g=Geometry(3,[.6,1.5],SoftTPS(.1)); (X,y),(Xv,yv),(Xt,yt)=make_task('interaction',3,seed=4,train=64,val=32,test=32)
 ta,ha,pa=train_one_layer(g,'A0',X,y,Xv,yv,steps=3,alpha=.1,seed=8)
 tq,hq,pq=train_one_layer(g,'Q1',X,y,Xv,yv,steps=3,alpha=.1,seed=8)
 assert max(abs(a['train_rmse']-b['train_rmse']) for a,b in zip(ha,hq))<1e-10
 assert torch.max(torch.abs(pa(ta,Xt)-pq(tq,Xt)))<1e-10

def test_q2_qw_training_curves_and_predictions_match():
 g=Geometry(3,[.6,1.5],SoftTPS(.1)); (X,y),(Xv,yv),(Xt,yt)=make_task('smooth_additive',3,seed=2,train=64,val=32,test=32)
 tq,hq,pq=train_one_layer(g,'Q2',X,y,Xv,yv,steps=3,alpha=.1,seed=9)
 tw,hw,pw=train_one_layer(g,'QW',X,y,Xv,yv,steps=3,alpha=.1,seed=9)
 assert max(abs(a['train_rmse']-b['train_rmse']) for a,b in zip(hq,hw))<1e-10
 assert torch.max(torch.abs(pq(tq,Xt)-pw(tw,Xt)))<1e-10
