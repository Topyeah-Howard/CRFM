import numpy as np,ctypes as ct,sys,time
from motion_long import motion,Rot
op=ct.CDLL('./vis.so').run
T=240;N=36;L=16
def surface(idx,mode):
 rng=np.random.default_rng(8000+idx)
 hole=idx%2;curved=idx//2%2
 n=rng.uniform(1.95,2.7) if curved else rng.uniform(6,14)
 inner=rng.uniform(.28,.59)*hole
 sy,sz=rng.uniform(.6,1.2),rng.uniform(.22,.82)
 # concentric side rings plus cap rings, 16 rings of markers in all cases
 if hole:
  rh=np.r_[np.ones(5),np.linspace(1,inner,5)[1:-1],np.full(5,inner),np.linspace(inner,1,5)[1:-1]]
  zh=np.r_[np.linspace(-1,1,5),np.ones(3),np.linspace(1,-1,5),-np.ones(3)]
 else:
  rh=np.r_[np.arange(1,6)/6,np.ones(6),np.arange(5,0,-1)/6]
  zh=np.r_[-np.ones(5),np.linspace(-1,1,6),np.ones(5)]
 f=[]
 for a in range(L if hole else L-1):
  for b in range(N):
   i=a*N+b;j=a*N+(b+1)%N;l=(i+N)%(N*L);m=(j+N)%(N*L)
   f.extend([[i,j,l],[l,j,m]])
 if not hole:
  for base in [0,(L-1)*N]:
   for b in range(1,N-1):f.append([base,base+b,base+b+1])
 f=np.array(f,'i')
 th=np.linspace(0,2*np.pi,4097)
 radius=(abs(np.cos(th))**n+abs(np.sin(th))**n)**(-1/n)
 area=np.r_[0,np.cumsum(radius[:-1]**2+radius[1:]**2)];area/=area[-1]
 phase=rng.random();u0=(np.arange(N)[None,:]+phase)/N
 t=np.arange(T)[:,None,None]/60
 speed=rng.uniform(.14,.35)*rng.choice([-1,1])
 freq=rng.uniform(.35,1.1);ang=rng.random()*6.28
 rho=rh[None,:,None];z=zh[None,:,None]
 rate=speed*(.2+.7*rho**2+.35*z)
 u=u0+t*rate*(mode==2)
 x=rho*np.interp(u%1,area,radius*np.cos(th));y=sy*rho*np.interp(u%1,area,radius*np.sin(th))
 x=np.broadcast_to(x,(T,L,N));y=np.broadcast_to(y,x.shape);z=np.broadcast_to(z*sz,x.shape)
 if mode==1:
  w=np.sin(2*np.pi*freq*t+ang)
  x=x+rng.uniform(.12,.38)*w*(z/sz)**2
  y=y+rng.uniform(.09,.28)*np.cos(2*np.pi*freq*t+ang)*x
 v=np.stack([x,y,z],3).reshape(T,-1,3)
 v*=.78/np.sqrt(np.mean((v[0]**2).sum(1)))
 return np.ascontiguousarray(v),f,[mode,hole,curved,n,inner,sy,sz]
def simulate(idx,mode,k):
 v,f,label=surface(idx,mode);g=np.random.default_rng(9000+idx)
 start=int(g.integers(0,17000))
 R=motion(['object','camera'][k],start+T)[0][-T:]@Rot.random(random_state=g).as_matrix()
 assert np.linalg.norm(v,axis=2).max()<3.4
 visible=np.zeros((T,N*L),'u1');take=np.ones(N*L,'u1')
 op(T,N*L,0,0,len(f),*[ct.c_void_p(w.ctypes.data) for w in (v,f,R,visible,take)])
 x=(v@R.transpose(0,2,1))[:,:,:2]
 return x,visible.astype(bool),label
if __name__=='__main__':
 from features import extract
 import multiprocessing as mp
 def run(i):
  idx,mode,k=i//6,i//2%3,i%2
  x,m,y=simulate(idx,mode,k)
  return extract(x,m),[idx,k]+y
 s=time.time();rows=[]
 with mp.Pool(6) as pool:
  for j,r in enumerate(pool.imap(run,range(112*6))):
   rows.append(r)
   if j%60==59:print(j+1,time.time()-s,flush=True)
 np.savez_compressed('samples.npz',x=np.array([x for x,y in rows]),y=np.array([y for x,y in rows]))
