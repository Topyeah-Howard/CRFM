import numpy as np
from scipy.spatial import ConvexHull
def extract(x,m):
 # x: 240,N,2 projected coordinates, m: 240,N bool. No topology or hidden points as input
 x=np.where(m[:,:,None],x,0.)
 z=np.arange(240).reshape(24,10)
 count=m.sum(1);ctr=x.sum(1)/count[:,None]
 c=np.where(m[:,:,None],x-ctr[:,None],0.)
 cov=c.transpose(0,2,1)@c/count[:,None,None]
 ev=np.linalg.eigvalsh(cov)
 radius=np.linalg.norm(c,axis=2)
 r0=np.linalg.norm(x,axis=2)
 s=np.sqrt(ev.sum(1))
 u=np.where(m,radius/s[:,None],np.inf);r=np.where(m,r0/s[:,None],np.inf)
 pick=np.arange(len(m))[:,None]
 ix=(np.array([0,.03,.1,.25,.5,.75,.95,.99])*(count[:,None]-1)).astype(int)
 geom=np.c_[np.sort(u)[pick,ix],np.sort(r)[pick,ix],s,ev[:,0]/ev[:,1],np.linalg.norm(ctr,axis=1)/s]
 pair=m[1:]&m[:-1]
 speed=np.linalg.norm(np.diff(x,axis=0),axis=2)
 geom=np.c_[geom,np.r_[0,(speed*pair).sum(1)/pair.sum(1)],np.r_[0,(m[1:]!=m[:-1]).mean(1)]]
 out=[]
 for block in z:
  t=block[-1];p=x[t,m[t]];h=ConvexHull(p)
  edge=np.diff(p[np.r_[h.vertices,h.vertices[0]]],axis=0)
  l=np.linalg.norm(edge,axis=1)/h.area
  vals=[h.volume/h.area**2,l.max(),l@l,h.volume/s[t]**2]
  for lag in [9,24,50]:
   a=np.arange(max(0,t-lag),t+1);mask=m[a].all(0)
   if mask.sum()<10:vals.extend([0]*6);continue
   v=x[a][:,mask].reshape(len(a),-1,2).transpose(0,2,1).reshape(len(a)*2,-1)
   v-=v.mean(1,keepdims=True)
   sv=np.linalg.svd(v,compute_uv=False)/np.linalg.norm(v)
   vals.extend([sv[1],sv[2],*np.log10(np.maximum(sv[3:6],1e-6)),np.std(np.linalg.norm(np.diff(v.reshape(-1,2,len(v.T)),axis=0),axis=1))])
  out.append(np.r_[geom[block].mean(0),geom[block].std(0),vals])
 return np.array(out,dtype='f')
