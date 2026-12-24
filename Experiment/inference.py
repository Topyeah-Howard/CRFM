from fast import *
from features import extract
def features2(x,m):
 features=[extract(x[t:t+240],m[t:t+240]) for t in range(0,len(x)-239,240)]
 def agg(x,q):
  a=np.where(q[:,:,None],x,0.);l,r=np.triu_indices(x.shape[2]);s=q.sum(1,keepdims=True)
  return np.c_[s/q.shape[1],a.sum(1)/s.clip(1),(a.transpose(0,2,1)@a)[:,l,r]/s.clip(1)]
 x=x.astype('f');t=np.arange(len(x));j=(t-1).clip(0);h=(t-2).clip(0)
 a=agg(np.concatenate([x,(x-x[j])*25,(x-2*x[j]+x[h])*500],axis=2).astype(float),m&m[j]&m[h]&(t>=2)[:,None])
 inputs=np.c_[a,agg(x.astype(float),m&~m[j]),agg(x[j].astype(float),~m&m[j])]
 return np.array(features),inputs.astype('f')
@torch.inference_mode()
def predict(uv,visible):
 """Return only next-frame XYZ for each time from 239 on, NaN where source invisible."""
 m=np.asarray(visible,bool);x=np.asarray(uv,float)
 if x.shape!=(*m.shape,2) or m.ndim!=2 or len(x)<240 or m.sum(1).min()<10 or not np.isfinite(x[m]).all():raise ValueError('Need at least 240 aligned frames of normalized 2D tracks')
 s,q=features2(np.where(m[...,None],x,0.),m)
 h,f=encode(torch.tensor(q[None]),torch.tensor(s[None]))
 net=Coordinate('gated')
 net.load_state_dict(torch.load('gated10.pt',weights_only=True));net.eval()
 w=net.out(h*net.weights(h,f))*net.scale
 return project(w[0],x,m)[239:]
