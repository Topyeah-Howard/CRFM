from longview import make,op,N,L,ct
from motion_long import motion,Rot
import numpy as np,torch,sys,os
from network import Loop,Observations
torch.set_grad_enabled(False);torch.set_num_threads(1)
net=Loop().eval()
net.load_state_dict(torch.load('baseline.pt',weights_only=True))
def series(kind,rep):
 q=motion(kind,1300,[121,267][rep])[0]
 for ax in range(3):
  t=([930,1010] if ax!=2 else [345,445])[rep]
  roll=Rot.from_euler('z',90 if ax==1 else 0,degrees=True).as_matrix()
  for step in [1,-1]:
   R=roll@q[t+step*np.arange(-119,2)]@q[t].T@roll.T
   w=Rot.from_matrix(R[-1]@R[-2].T).as_rotvec()*180/np.pi
   assert abs(w).argmax()==ax
   yield R,w
def forward(x,m):
 g,l=Observations(x,m).windows(np.array([0,0]),np.array([119,120]),np.tile(np.arange(576),(2,1)))
 return g,l
def render(v,f,R):
 m=np.zeros((len(R),576),'u1');take=np.ones(576,'u1')
 V=np.ascontiguousarray(np.broadcast_to(v,(len(R),576,3)))
 op(len(R),576,0,0,len(f),*[ct.c_void_p(a.ctypes.data) for a in (V,f,R,m,take)])
 return (v@R.transpose(0,2,1)).astype('f'),m.astype(bool)
def test(i):
 idx,k=divmod(i,2)
 v,f,(_,_,shape)=make(idx*6+k)
 data=[]
 for rep in range(2):
  for angle in [15,45,75]:
   pose=Rot.from_euler('ZYZ',[[19,angle,37],[103,angle,122]][rep],degrees=True).as_matrix()
   clips=[]
   for R,w in rotations[k,rep]:
    p,m=render(v,f,np.ascontiguousarray(R@pose))
    g,l=forward(np.where(m[:-1,:,None],p[:-1,:,:2],np.nan),m[:-1])
    clips.append((g,l,p[-2:],m[-3:].all(0),w))
   g,l,p,m,w=map(np.stack,zip(*clips))
   ok=m.all(0);assert ok.sum()>0
   assert np.max(abs(p[:,0]-p[:1,0]))<1e-6
   path=f'{i}_{rep}_{angle}.npz'
   hist='../conditions/raw/'+path
   if os.path.exists(hist):
    with np.load(hist) as old:
     assert np.array_equal(np.flatnonzero(ok),old['v']) and np.array_equal(old['p'],p[:,:,ok])
   np.savez('evalcache/'+path,v=np.where(ok)[0],shape=shape,w=w,p=p[:,:,ok],g=g,x=l[:,:,ok])
rotations={(m,r):list(series(kind,r)) for m,kind in enumerate(['object','camera']) for r in range(2)}
if __name__=='__main__':
 for i in range(int(sys.argv[1]),168,5):
  test(i);print(i,flush=True)
