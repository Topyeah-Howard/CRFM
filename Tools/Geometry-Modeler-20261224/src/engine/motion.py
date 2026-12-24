import numpy as np
from scipy.spatial.transform import Rotation
def proper(a):
 u,s,v=np.linalg.svd(a)
 u[...,2]*=np.linalg.det(u@v)[...,None]
 return u@v

def fit(X,split):
 # Centred orthographic, row vectors. Never return changed source coordinates.
 ok=np.isfinite(X).all(2)
 y=np.where(ok[...,None],X,0.).astype(float)
 step=proper(y[1:split].transpose(0,2,1)@y[:split-1])
 R=[np.eye(3)]
 for d in step:R.append(d@R[-1])
 R=np.array(R)
 visible=ok[:split].astype(float)
 index,track=np.where(visible)
 xy=y[index,track,:2]
 def solve_tracks():
  a=visible.T@(R[:,2,:,None]*R[:,2,None,:]).reshape(split,9)
  a=visible.sum(0)[:,None,None]*np.eye(3)-a.reshape(-1,3,3)
  b=sum(y[:split,:,j].T@R[:,j] for j in range(2))
  return (np.linalg.pinv(a,hermitian=True)@b[...,None])[...,0]
 def update(rot,p,idx,ids,uv):
  xyz=np.einsum('nij,nj->ni',rot[idx],p[ids])
  x,y,z=xyz.T
  dx,dy=(uv-xyz[:,:2]).T
  def add(val):return np.bincount(idx,val,minlength=len(rot))
  zz=add(z*z);xz=-add(x*z);yz=-add(y*z);zero=zz*0
  A=np.array([[zz,zero,xz],[zero,zz,yz],[xz,yz,add(x*x+y*y)]]).transpose(2,0,1)
  b=np.array([-add(z*dy),add(z*dx),add(x*dy-y*dx)]).T
  w=(np.linalg.pinv(A,hermitian=True)@b[...,None])[...,0]
  return Rotation.from_rotvec(w).as_matrix()@rot,np.sqrt(np.mean(dx**2+dy**2))
 for j in range(20):
  p=solve_tracks()
  R,e=update(R,p,index,track,xy)
  if j in (0,5,19):print('fit pixel-track RMSE (model units)',j,e,flush=True)
 p=solve_tracks()
 available=visible.sum(0)>1
 idx,ids=np.where(ok[split:]&available)
 uv=y[split+idx,ids,:2]
 r=proper(y[split:,available].transpose(0,2,1)@p[available])
 for j in range(8):r,e=update(r,p,idx,ids,uv)
 print('current track RMSE',e,flush=True)
 return np.concatenate([R,r]),p,available
if __name__=='__main__':
 import sys
 i=sys.argv[1]
 x=np.load('input/xyz'+i+'.npy',mmap_mode='r')
 np.savez('motion'+i+'.npz',**dict(zip(['R','P','valid'],fit(x,int(len(x)*.8)))))
