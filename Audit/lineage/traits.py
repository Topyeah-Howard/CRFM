import numpy as np,torch
from torch import nn
from features import extract
from online import MotionTracker
tags=['Through-Hole','Flat-End Prism','Near-Straight Segment','Curved Segment','Rigid Motion','Deformation','Differential Flow']
names=['Square Prism','Hollow Square Prism','Cylinder','Hollow Cylinder','Rounded Box','Square Torus','Spheroid','Circular Torus']
def labels(c,m):
 tube=c<4;rounding=c%4>=2
 return np.stack([c%2,tube,tube|~rounding,~tube|rounding,m==0,m==1,m==2],-1).astype('f')
class Traits(nn.Module):
 def __init__(self,d):
  super().__init__()
  self.local=nn.Sequential(nn.Linear(d,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
  self.history=nn.GRU(48,48,batch_first=True)
  self.emb=nn.Sequential(nn.Linear(144,48),nn.SiLU(),nn.Linear(48,24))
  self.head=nn.Sequential(nn.Linear(168,64),nn.SiLU(),nn.Linear(64,len(tags)))
 def encode(self,x):
  h,_=self.history(self.local(x))
  a=torch.cat([h.mean(1),h.amax(1),h[:,-1]],1)
  return torch.cat([a,nn.functional.normalize(self.emb(a))],1)
 def forward(self,x):return self.head(self.encode(x)).sigmoid()
def load(path):
 ck=torch.load(path,map_location='cpu',weights_only=True)
 n=Traits(len(ck['mu']));n.load_state_dict(ck['model']);n.eval()
 return n,ck
@torch.inference_mode()
def evaluate(uv,visible,path='Traits317.pt'):
 x=np.asarray(uv,dtype=float);v=np.asarray(visible,dtype=bool)
 if x.ndim!=3 or x.shape[2]!=2 or x.shape[:2]!=v.shape or len(x)<240:raise ValueError('Need at least 240 frames of aligned vertex tracks')
 if v.sum(1).min()<10 or not np.isfinite(x[v]).all():raise ValueError('Insufficient visible vertices')
 n,c=load(path);tracker=MotionTracker()
 w=np.stack([tracker.step(a,b) for a,b in zip(x,v)])
 stops=list(range(240,len(x)+1,240))
 if stops[-1]!=len(x):stops.append(len(x))
 z=torch.tensor(np.stack([extract(x[i-240:i],v[i-240:i]) for i in stops]))
 p=n(((z-c['mu'])/c['scale']).clamp(-6,6)).numpy()
 return {'rotation':w,'ends':stops,'windows':p,'traits':dict(zip(tags,np.average(p,axis=0,weights=np.diff([0]+stops)).tolist()))}
