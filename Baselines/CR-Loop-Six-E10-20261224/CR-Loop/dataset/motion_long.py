import numpy as np
from scipy.spatial.transform import Rotation as Rot
def motion(kind,steps=4800,phase=0.):
 t=np.arange(steps,dtype=float);z=np.zeros((len(t),3));I=np.tile(np.eye(3),(len(t),1,1))
 if kind=='object':
  az=17+phase+2.6*t+10*np.sin(2*np.pi*t/400)
  el=-90+.075*t+5*np.sin(2*np.pi*t/800)
  roll=14*np.sin(2*np.pi*t/510)
  O=Rot.from_euler('ZYX',np.c_[az,90-el,roll],degrees=True).inv().as_matrix()
  C=I;radius=np.full(len(t),6.)
 else:
  assert kind=='camera'
  az=54+phase-3.35*t+13*np.sin(2*np.pi*t/550)
  el=90-.075*t+7*np.sin(2*np.pi*t/1200)
  roll=9*np.sin(2*np.pi*t/340)
  O=np.broadcast_to(Rot.from_euler('xyz',[31,-47,73],degrees=True).as_matrix(),I.shape)
  C=Rot.from_euler('ZYX',np.c_[az,90-el,roll],degrees=True).inv().as_matrix()
  radius=6+.45*np.sin(2*np.pi*t/640)
 center=C[:,2]*radius[:,None]
 dv=np.vstack([z[0],np.diff(center,axis=0)])
 w=np.vstack([z[0],Rot.from_matrix(C[1:].transpose(0,2,1)@C[:-1]).as_rotvec()])
 def unit(x):
  n=np.linalg.norm(x,axis=1,keepdims=True)
  return np.divide(x,n,out=np.zeros_like(x),where=n>0)
 assert np.allclose(C@center[:,:,None],np.c_[z[:,:2],radius][:,:,None])
 assert np.allclose(Rot.from_rotvec(w[1:]).as_matrix()@C[:-1].transpose(0,2,1),C[1:].transpose(0,2,1))
 u=np.column_stack([t,dv,w,unit(dv),unit(w),center,-C[:,2],C[:,0],C[:,1]])
 if kind=='object':assert not u[:,1:7].any()
 else: assert (np.linalg.norm(dv[1:],axis=1)>0).all() and (np.linalg.norm(w[1:],axis=1)>0).all()
 return np.ascontiguousarray(C@O),u
