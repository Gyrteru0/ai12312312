from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import torch
from src.kernels import TPS,Gaussian,Matern32,SoftTPS
from src.multishell_quotient_forward import Geometry
from src.synthetic_data import make_task
from src.training import train_one_layer

def ker(d):
    return {'TPS':TPS(),'Gaussian':Gaussian(d.get('lengthscale',1.)),'Matern32':Matern32(d.get('lengthscale',1.)),'SoftTPS':SoftTPS(d.get('epsilon',.1))}[d['kernel']]
def run_id(cell):
    return hashlib.sha256(json.dumps(cell,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--config',required=True); ap.add_argument('--skip-existing',action='store_true'); args=ap.parse_args()
    c=json.load(open(args.config)); out=Path('results'); out.mkdir(exist_ok=True); path=out/'gate1.jsonl'
    existing={json.loads(x).get('run_id') for x in path.read_text().splitlines()} if args.skip_existing and path.exists() else set()
    with path.open('a') as f:
      for seed in c['seeds']:
       for task in c['tasks']:
        for spec in c['models']:
          dtype=torch.float64 if spec.get('dtype','fp64')=='fp64' else torch.float32
          cell={'seed':seed,'task':task,'n':c['n'],'split':c['split'],'steps':c['steps'],'alpha':c['alpha'],'model':spec,'dtype':str(dtype),'solver':'trust_lm','model_lambda':c.get('model_regularization_lambda',0.)}
          rid=run_id(cell)
          if rid in existing: continue
          g=Geometry(c['n'],spec['radii'],ker(spec),dtype=dtype)
          (X,y),(Xv,yv),(Xt,yt)=make_task(task,c['n'],seed,**c['split'],dtype=dtype)
          start=time.time(); theta,h,predict=train_one_layer(g,spec['parameterization'],X,y,Xv,yv,c['steps'],c['alpha'],seed)
          test=float(torch.mean((predict(theta,Xt)-yt)**2).sqrt())
          rec={'run_id':rid,'timestamp':time.time(),'seed':seed,'task':task,'dtype':str(dtype),'kernel':spec['kernel'],'kernel_params':{k:v for k,v in spec.items() if k not in ('kernel','radii','parameterization','dtype')},'n':c['n'],'A':len(spec['radii']),'radii':spec['radii'],'backend':'R2','parameterization':spec['parameterization'],'metric':'M0' if spec['parameterization']=='A0' else ('M1' if spec['parameterization']=='Q1' else ('MW' if spec['parameterization']=='QW' else 'M2')),'solver':'trust_lm','lm_alpha_initial':c['alpha'],'lm_alpha_final':h[-1]['alpha'],'model_regularization_lambda':c.get('model_regularization_lambda',0.),'split':c['split'],'wall_time':time.time()-start,'condition':g.report['condition'],'lambda_min':g.report['lambda_min'],'lambda_max':g.report['lambda_max'],'train_rmse':h[-1]['train_rmse'],'val_rmse':h[-1]['val_rmse'],'test_rmse':test,'history':h}
          f.write(json.dumps(rec)+'\n');f.flush();print(json.dumps({k:v for k,v in rec.items() if k!='history'}))
if __name__=='__main__': main()
