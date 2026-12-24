from longview import *
import os
def sequence(i,test):
 idx,k=divmod(i,2)
 v,f,y=make(idx*6+k)
 if test:R=motion(['object','camera'][k],960,phase=73.)[0]@Rot.from_euler('zyx',[22,-37,17],degrees=True).as_matrix()
 else:
  g=np.random.default_rng(983117+i)
  start=int(g.integers(0,16000))
  R=motion(['object','camera'][k],start+720,phase=g.uniform(0,360))[0][start:]@Rot.random(random_state=g).as_matrix()
 visible=np.zeros((len(R),N*L),'u1');take=np.ones(N*L,'u1')
 v=np.ascontiguousarray(np.broadcast_to(v,(len(R),N*L,3)))
 op(len(R),N*L,0,0,len(f),*[ct.c_void_p(w.ctypes.data) for w in (v,f,R,visible,take)])
 P=v@R.transpose(0,2,1)
 return P,visible.astype(bool)
def features2(x,m):
 features=[extract(x[t:t+240],m[t:t+240]) for t in range(0,len(x),240)]
 def agg(x,q):
  a=np.where(q[:,:,None],x,0.);l,r=np.triu_indices(x.shape[2]);s=q.sum(1,keepdims=True)
  return np.c_[s/q.shape[1],a.sum(1)/s.clip(1),(a.transpose(0,2,1)@a)[:,l,r]/s.clip(1)]
 x=x.astype('f');t=np.arange(len(x));j=(t-1).clip(0);h=(t-2).clip(0)
 a=agg(np.concatenate([x,(x-x[j])*25,(x-2*x[j]+x[h])*500],axis=2).astype(float),m&m[j]&m[h]&(t>=2)[:,None])
 inputs=np.c_[a,agg(x.astype(float),m&~m[j]),agg(x[j].astype(float),~m&m[j])]
 return np.array(features),inputs.astype('f')
def generate(i):
 P,m=sequence(i,False);s,u=features2(P[:,:,:2],m)
 np.savez('cache/tr%d.npz'%i,p=P.astype('f'),m=m,x=s,inputs=u)
 P,m=sequence(i,True)
 np.savez('cache/te%d.npz'%i,p=P.astype('f'),m=m)
if __name__=='__main__':
 os.makedirs('cache',exist_ok=True)
 with mp.Pool(5) as pool:
  for j in pool.imap_unordered(generate,range(168)):
   print(j,flush=True)
