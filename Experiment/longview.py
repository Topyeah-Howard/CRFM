from synth import *
from features import extract
import multiprocessing as mp
def make(i):
 idx,mode,k=i//6,i//2%3,i%2
 rng=np.random.default_rng(74331+idx)
 typ=(idx//4)%3
 v,f,y=surface(500+idx,0);hole=idx%2;rounded=(idx//2)%2
 if hole:
  inner=rng.uniform(.24,.54);rho=np.r_[np.ones(5),np.linspace(1,inner,5)[1:-1],np.full(5,inner),np.linspace(inner,1,5)[1:-1]]
 else:rho=np.r_[np.arange(1,6)/6,np.ones(6),np.arange(5,0,-1)/6]
 z=v[0,::N,2];z=z/max(abs(z))
 phi=np.tile(np.arange(N)*2*np.pi/N,L)+rng.random()
 if typ!=0:
  if hole:
   a=np.arange(L)*2*np.pi/L
   z=np.sin(a);rho=.5*(1+inner)+.5*(1-inner)*np.cos(a)
  else:
   z=np.linspace(-.995,.995,L);rho=np.sqrt(1-z*z)
 rho=np.repeat(rho,N);z=np.repeat(z,N)
 t=np.arange(T)[:,None]/60
 if mode==1:
  phase=phi+rng.uniform(.18,.88)*np.sin(rng.uniform(2.1,6)*t+rng.random()*6.28)*z
 elif mode==2:
  phase=phi+t*rng.choice([-1.,1.])*rng.uniform(.65,1.85)*(1-rng.uniform(.4,.9)*rho**2+rng.choice([0,.18])*z)
 else:phase=phi+0*t
 if typ==0 and not rounded:
  r=(abs(np.sin(phase))**10+abs(np.cos(phase))**10)**(-.1)
 else:r=1
 x=rho*np.cos(phase)*r;y=rho*np.sin(phase)*r;zz=np.broadcast_to(z,phase.shape)
 if typ!=0 and not rounded:
  def b(u):return np.sign(u)*abs(u)**rng.uniform(.28,.48)
  x,y=b(x),b(y)
  if not hole:zz=b(zz)
 v=np.stack([x,y*rng.uniform(.68,1.24),zz*rng.uniform(.22,1.1)],axis=2)
 v*=rng.uniform(.70,.85)/np.sqrt((v[0]**2).sum(1).mean())
 return v[0],f,[idx,k,2*rounded+hole+4*int(typ!=0)]
def run(i,raw=False):
 idx,k=divmod(i,2)
 v,f,y=make(idx*6+k);v=np.ascontiguousarray(np.broadcast_to(v,(960,N*L,3)))
 R=motion(['object','camera'][k],960,phase=73.)[0]@Rot.from_euler('zyx',[22,-37,17],degrees=True).as_matrix()
 visible=np.zeros((960,N*L),'u1');take=np.ones(N*L,'u1')
 op(960,N*L,0,0,len(f),*[ct.c_void_p(w.ctypes.data) for w in (v,f,R,visible,take)])
 x=(v@R.transpose(0,2,1))[:,:,:2];m=visible.astype(bool)
 if raw:return x,m
 features=[extract(x[t:t+240],m[t:t+240]) for t in range(0,960,240)]
 def agg(x,q):
  a=np.where(q[:,:,None],x,0.);l,r=np.triu_indices(x.shape[2]);s=q.sum(1,keepdims=True)
  return np.c_[s/q.shape[1],a.sum(1)/s.clip(1),(a.transpose(0,2,1)@a)[:,l,r]/s.clip(1)]
 x=x.astype('f');t=np.arange(960);j=(t-1).clip(0);h=(t-2).clip(0)
 a=agg(np.concatenate([x,(x-x[j])*25,(x-2*x[j]+x[h])*500],axis=2).astype(float),m&m[j]&m[h]&(t>=2)[:,None])
 inputs=np.c_[a,agg(x.astype(float),m&~m[j]),agg(x[j].astype(float),~m&m[j])]
 w=Rot.from_matrix(R[1:]@R[:-1].transpose(0,2,1)).as_rotvec()
 return features,y,inputs.astype('f'),w
if __name__=='__main__':
 with mp.Pool(5) as pool: rows=pool.map(run,range(168))
 np.savez_compressed('long.npz',**dict(zip(['x','y','inputs','w'],map(np.stack,zip(*rows)))))
