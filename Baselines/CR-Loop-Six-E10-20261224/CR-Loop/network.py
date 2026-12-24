import torch
from torch import nn
import numpy as np
from observe import Observations
class Loop(nn.Module):
 def __init__(self):
  super().__init__()
  self.context=nn.Sequential(nn.Linear(161,96),nn.SiLU(),nn.Linear(96,48),nn.SiLU())
  self.start=nn.Linear(48+21,36)
  self.cell=nn.Sequential(nn.Linear(36+36+3,64),nn.SiLU(),nn.Linear(64,72))
  self.coord=nn.Linear(12,3)
  self.traits=nn.Linear(12,4)
  self.motion=nn.Linear(12,3)
 def forward(self,g,x,k=8):
  ctx=self.context(g).unsqueeze(-2).expand(*x.shape[:-1],48)
  seed=self.start(torch.cat((ctx,x),-1)).tanh()
  h=seed
  out=[]
  for _ in range(k):
   prev=self.coord(h[...,24:])
   val,gate=self.cell(torch.cat((seed,h,prev),-1)).chunk(2,-1)
   h=h+gate.sigmoid()*(val.tanh()-h)
   s,m,p=h.chunk(3,-1)
   raw=self.coord(p)
   xyz=torch.cat([x[...,:2]+raw[...,:2]/32,raw[...,2:]],-1)
   out.append((xyz,self.traits(s),self.motion(m)))
  return out

@torch.inference_mode()
def predict(net,uv,visible,k=4):
 if k<1:raise ValueError('k')
 obs=Observations(uv,visible)
 g,x=obs.windows(np.array([0]),np.array([len(uv)]),np.arange(uv.shape[1])[None])
 y=net(torch.from_numpy(g),torch.from_numpy(x),k)[-1][0][0].numpy()
 y[~visible[-1]]=np.nan
 return y
