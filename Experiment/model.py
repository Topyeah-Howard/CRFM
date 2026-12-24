import torch,numpy as np
from torch import nn
from learn import Direction
from traits import load
torch.set_num_threads(1)
@torch.no_grad()
def encode(q,structure):
 old=torch.load('Aug317_10.pt',map_location='cpu',weights_only=True)
 base=Direction(40);base.load_state_dict(old['net']);base.eval()
 n,c=load('Traits317.pt')
 s=n(((structure.flatten(0,1)-c['mu'])/c['scale']).clamp(-6,6)).reshape(*structure.shape[:2],7)
 s=s.cumsum(1)/torch.arange(1,s.shape[1]+1)[None,:,None]
 ix=torch.arange(q.shape[1]);si=(ix+1)//240-1
 s=s[:,si.clamp_min(0)]*(si>=0)[None,:,None]
 x=((q-old['mean'])/old['std']).clamp(-8,8)
 h=torch.cat([base.gru(base.enc(b))[0] for b in x.split(12)])
 return h,s
class Coordinate(nn.Module):
 def __init__(self,mode):
  super().__init__();self.mode=mode
  ck=torch.load('Aug317_10.pt',map_location='cpu',weights_only=True)
  self.register_buffer('scale',ck['scale'])
  self.out=nn.Linear(48,3);self.out.load_state_dict({k[4:]:v for k,v in ck['net'].items() if k.startswith('out.')})
  self.gate=nn.Sequential(nn.Linear(55,48),nn.SiLU(),nn.Linear(48,48))
  nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
 def weights(self,h,s):
  if self.mode=='base':return torch.ones_like(h)
  if self.mode=='control':s=torch.zeros_like(s)
  return 2*torch.sigmoid(self.gate(torch.cat([h,s],-1)))
 def forward(self,h,s,uv,m):
  w=self.out(h*self.weights(h,s))*self.scale
  return decode(w,uv,m)
def rotation(w):
 x,y,z=w.unbind(-1);o=x*0
 K=torch.stack([o,-z,y,z,o,-x,-y,x,o],-1).unflatten(-1,(3,3))
 t=torch.linalg.vector_norm(w,dim=-1)[:,:,None,None]/np.pi
 return torch.eye(3,dtype=w.dtype)+torch.sinc(t)*K+.5*torch.sinc(t/2).square()*(K@K)
def decode(w,uv,m):
 # Causal weighted orthographic depth reconstruction, no depth or true rotation input
 w=w.double();uv=uv.double()*m[...,None];n=uv.shape[1]
 D=rotation(w)
 R=torch.cat([torch.eye(3,dtype=w.dtype).expand(len(w),1,3,3),D[:,:-1]],1)
 d=1
 while d<n:
  R=torch.cat([R[:,:d],R[:,d:]@R[:,:-d]],1);d*=2
 r=R[:,:,2,:];u=uv@R[:,:,:2,:]
 a=torch.exp(.022*torch.arange(n,dtype=w.dtype))[None,:,None,None]
 def accum(t):return (t*a).cumsum(1)/a
 B=accum(m[...,None]*(r[...,None]*r[...,None,:]).flatten(2)[:,:,None,:])
 b=(B.unflatten(-1,(3,3))@r[:,:,None,:,None]).squeeze(-1)
 num=(accum(u)*r[:,:,None,:]+b*u).sum(-1)
 den=accum(m[...,None].double()).squeeze(-1)-(r[:,:,None,:]*b).sum(-1)
 depth=num/(den.clamp_min(0)+.002)
 p=torch.cat([uv,depth[...,None]],-1)
 return (p@D.transpose(-1,-2)).float()
