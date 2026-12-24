import numpy as np

def prefix(x):
 return np.concatenate([np.zeros_like(x[:1],dtype='d'),x.cumsum(0,dtype='d')])

class Observations:
 def __init__(self,uv,visible):
  assert uv.shape==visible.shape+(2,) and visible.dtype==bool
  x=np.where(visible[...,None],uv,0).astype('f')
  assert np.isfinite(x).all()
  self.m=m=visible
  self.x=x
  v=np.diff(x,axis=0,prepend=x[:1])*32
  a=np.diff(v,axis=0,prepend=v[:1])*20
  prev=np.roll(m,1,axis=0);ok=m&prev&np.roll(prev,1,axis=0)
  ok[:2]=False
  v[~(m&prev)]=0;a[~ok]=0
  self.local=w=np.concatenate([x,v,a],-1)
  # Per-frame first and second moments of observed 2D position and its finite differences.
  def moments(y,mask):
   z=y*mask[...,None];cnt=mask.sum(1,keepdims=True)
   lo,hi=np.triu_indices(y.shape[-1]);div=cnt.clip(1)
   return np.c_[cnt/y.shape[1],z.sum(1)/div,(z.transpose(0,2,1)@z)[:,lo,hi]/div]
  self.g=g=np.c_[moments(w,ok),moments(x,m&~prev),moments(np.roll(x,1,axis=0),prev&~m)].astype('f')
  self.G=prefix(g)
  self.L=prefix(np.concatenate([x,x*x,m[...,None]],-1))
 def windows(self,start,end,ids):
  # end exclusive. Every local derivative is wholly inside each window.
  assert np.all(end-start>=4) and np.all(start>=0) and end.max()<=len(self.x)
  t=end-1
  def mean(d):
   k=np.maximum(start+2,end-d)
   return (self.G[end]-self.G[k])/(end-k)[:,None]
  g=np.c_[self.g[t],mean(12),mean(60),mean(end-start),np.log((end-start)/60)]
  def local(d):
   k=np.maximum(start,end-d)
   r=self.L[end[:,None],ids]-self.L[k[:,None],ids]
   return np.concatenate([r[...,:4]/r[...,4:].clip(1),r[...,4:]/(end-k)[:,None,None]],-1)
  p=np.concatenate([self.local[t[:,None],ids],local(15),local(60),local(end-start)],-1)
  return g.astype('f'),p.astype('f')
