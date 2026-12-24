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
def build(i):
 for test,split in [(False,'tr'),(True,'te')]:
  p,m=sequence(i,test)
  np.savez('../cache/%s%d.npz'%(split,i),p=p.astype('f'),m=m)
if __name__=='__main__':
 with mp.Pool(4) as pool:pool.map(build,range(168))
