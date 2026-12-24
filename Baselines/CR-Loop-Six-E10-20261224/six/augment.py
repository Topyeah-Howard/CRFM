from longview import make,op,ct
from motion_long import Rot,motion
from observe import Observations
import numpy as np,sys,os,pandas as pd
NPTS=576
def render(v,f,R):
 R=np.ascontiguousarray(R);m=np.zeros((len(R),NPTS),'u1');take=np.ones(NPTS,'u1')
 V=np.ascontiguousarray(np.broadcast_to(v,(len(R),NPTS,3)))
 op(len(R),NPTS,0,0,len(f),*[ct.c_void_p(a.ctypes.data) for a in (V,f,R,m,take)])
 return (v@R.transpose(0,2,1)).astype('f'),m.astype(bool)
def build(i):
 idx,k=divmod(i,2);v,f,_=make(idx*6+k)
 rng=np.random.default_rng(423700+i)
 data=[];audit=[]
 for plane in [0,2]:
  for binid in range(3):
   center=int(rng.integers(875,1520) if plane==0 else rng.integers(2020,2780))
   q=motions[k][center-120:center+121]
   angle=30*binid+rng.uniform(2,28)
   pose=Rot.from_euler('ZYZ',[rng.uniform(0,360),angle if rng.random()<.5 else 180-angle,rng.uniform(0,360)],degrees=True).as_matrix()
   base=q@q[120].T@pose
   p,m=render(v,f,base)
   for axis in ([0,1] if plane==0 else [2]):
    rho=Rot.from_euler('z',90 if axis==1 else 0,degrees=True).as_matrix().round()
    for step in [1,-1]:
     R=rho@base[::step];P=p[::step]@rho.astype('f').T;M=m[::step]
     w=Rot.from_matrix(R[1:]@R[:-1].transpose(0,2,1)).as_rotvec()
     t0=np.arange(61,241)
     good=t0[(abs(w[t0-1]).argmax(1)==axis)&(np.sign(w[t0-1,axis])==np.sign(w[120,axis]))]
     assert 121 in good,(i,plane,center,w[120])
     # Ten targets per epoch per direction; rotate the extra bin across models.
     ep=np.repeat(np.arange(10),3+int(binid==idx%3))
     t=rng.choice(good,len(ep),replace=False);t[0]=121
     length=np.minimum(t,rng.choice([60,120,120,120,180,240],len(t)));length[0]=120
     ids=rng.random((len(t),576)).argpartition(96,axis=1)[:,:96]
     e=(t[:,None]+[-1,0]).ravel();j=e.reshape(-1,2,1)
     valid=M[j,ids[:,None,:]]&M[j-1,ids[:,None,:]]
     ok=valid.all(1)
     ix=np.argsort(~ok,axis=1,kind='stable')[:,:40];u=np.arange(len(t))[:,None]
     ids=ids[u,ix];ok=ok[u,ix]
     g,x=Observations(P[...,:2],M).windows(np.repeat(t-length,2),e,ids.repeat(2,0))
     y=P[j,ids[:,None,:]]
     data.append([ep,g.reshape(-1,2,161),x.reshape(-1,2,40,21),y,ok])
     ang=np.degrees(np.arccos(np.clip(abs(R[t-1,2,2]),0,1)))
     name='XYZ'[axis]+('+' if w[120,axis]>0 else '-')
     audit.extend(zip([name]*len(ep),ep+1,t,length,ang,ok.sum(1),[center]*len(ep)))
 a,b,c,d,e=[np.concatenate(l) for l in zip(*data)]
 assert (np.bincount(a)==60).all()
 ix=np.argsort(a,kind='stable')
 np.savez('new/%d.npz'%i,g=b[ix],x=c[ix],y=d[ix],ok=e[ix])
 pd.DataFrame(audit,columns='turn epoch frame duration angle supervised center'.split()).iloc[ix].to_csv('new/%d.csv'%i,index=False)
if __name__=='__main__':
 motions=[motion(kind,3000,phase=31.)[0] for kind in ['object','camera']]
 for i in range(int(sys.argv[1]),168,5):
  build(i);print(i,flush=True)
