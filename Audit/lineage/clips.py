from synth import *
from features import extract
import multiprocessing as mp
def make(profile,idx,mode,k):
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
 g=np.random.default_rng(33000+idx)
 R=motion(['object','camera'][k],T,phase=g.uniform(0,360))[0]@Rot.random(random_state=g).as_matrix()
 R=transform(profile,idx,k,R)
 visible=np.zeros((T,N*L),'u1');take=np.ones(N*L,'u1')
 op(T,N*L,0,0,len(f),*[ct.c_void_p(w.ctypes.data) for w in (v,f,R,visible,take)])
 x=(v@R.transpose(0,2,1))[:,:,:2]
 noise=rng.normal(size=x.shape)*rng.choice([0.,.0005,.0015])
 return extract(x+noise,visible.astype(bool)),[idx,k,mode,hole,rounded,typ]
def transform(profile,idx,k,R):
 t=np.arange(T)/60
 if profile==0:return R
 if profile in [1,2,3,4,5,6,21,22,23]:
  axis,deg={1:('x',25),2:('x',-55),3:('y',15),4:('y',45),5:('y',-60),6:('z',90),21:('y',-30),22:('y',60),23:('x',45)}[profile]
  return Rot.from_euler(axis,deg,degrees=True).as_matrix()@R
 g=np.random.default_rng(782224+profile*100+idx//4)
 if profile==7:return Rot.random(random_state=g).as_matrix()@R[::-1]
 if profile==8:return Rot.from_euler('xy',[45,-35],degrees=True).as_matrix()@R
 if profile==9:return Rot.from_euler('zy',[35,70],degrees=True).as_matrix()@R
 if profile==10:return Rot.random(random_state=g).as_matrix()@R
 rate=[-135,165][k]
 theta={11:rate*(.4*t+.15*t**2),12:rate*1.05*np.sin(t*1.65),24:rate*(t+.27*np.sin(2.5*t)),25:rate*.84*np.sin(1.9*t+.35)}[profile]
 return Rot.from_euler('zyx',np.c_[theta,45*np.sin(t*1.15),23*np.cos(t*.78)],degrees=True).as_matrix()@Rot.random(random_state=g).as_matrix()
def work(args):
 p,i,m,k=args;x,y=make(p,i,m,k)
 c=2*y[4]+y[3]+4*int(y[5]>0)
 return x,y[:5]+[c,1,p]
if __name__=='__main__':
 import time
 start=time.time()
 with mp.Pool(6) as pool:
  for part in ['train','test']:
   tasks=[]
   for i in range(84):
    if i//4%3==0:continue
    n=i%4
    ps=range(1,13) if n==0 else ([2,3,4,7,11,12] if n==1 else [4,7,12])
    if part=='test': ps=range(21,26) if n<2 else []
    for p in ps:
     tasks.extend([(p,i,m,k) for m in range(3) for k in range(2)])
   rows=[]
   for j,r in enumerate(pool.imap(work,tasks,chunksize=4)):
    rows.append(r)
    if j%240==239: print(part,j+1,time.time()-start,flush=True)
   np.savez_compressed(part+'Plus.npz',x=np.stack([a for a,b in rows]),y=[b for a,b in rows])
   print(part,len(tasks),time.time()-start,flush=True)
