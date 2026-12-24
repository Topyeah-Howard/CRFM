from observe import *
import multiprocessing as mp,os
def build(i):
 with np.load('cache/tr%d.npz'%i) as f:p,m=f['p'],f['m']
 obs=Observations(p[...,:2],m)
 rng=np.random.default_rng(317+i)
 N=320
 t=rng.integers(60,len(m),N)
 length=np.minimum(t,rng.choice([60,120,240,480,720],N))
 ids=rng.random((N,576)).argpartition(96,axis=1)[:,:96]
 e=(t[:,None]+[-1,0]).ravel()
 g,x=obs.windows(np.repeat(t-length,2),e,ids.repeat(2,0))
 q=ids[:,None,:];j=e.reshape(-1,2,1)
 y=p[j,q];valid=m[j,q]&m[j-1,q];ok=valid.all(1)&m[t[:,None]-2,ids]
 np.savez('bank/%d.npz'%i,g=g.reshape(N,2,-1),x=x.reshape(N,2,96,-1),y=y,ok=ok)
if __name__=='__main__':
 os.makedirs('bank',exist_ok=True)
 with mp.Pool(4) as pool:
  for j,_ in enumerate(pool.imap_unordered(build,range(168))):
   if j%20==0:print(j,flush=True)
