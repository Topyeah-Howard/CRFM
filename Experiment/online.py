"""Streaming inference. uv is [N,2] in the same normalized image coordinates as training, mask is boolean [N]."""
from learn import Direction,torch,np
class MotionTracker:
 def __init__(self,path='Aug317_10.pt'):
  ck=torch.load(path,map_location='cpu',weights_only=True)
  self.net=Direction(40);self.net.load_state_dict(ck['net']);self.net.eval()
  self.mean,self.std,self.scale=ck['mean'],ck['std'],ck['scale']
  self.prev=[];self.h=None
 @torch.inference_mode()
 def step(self,uv,mask):
  x=np.array(uv,np.float32);m=np.array(mask,bool);x[~m]=0
  b,n=self.prev[-1] if self.prev else (x,m)
  a,o=self.prev[-2] if len(self.prev)>1 else (b,n)
  def agg(u,valid):
   u=(u*valid[:,None]).astype(float);N=valid.sum();l,r=np.triu_indices(u.shape[1])
   return np.r_[N/len(m),u.sum(0)/max(N,1),(u.T@u)[l,r]/max(N,1)]
  q=np.r_[agg(np.c_[x,(x-b)*25,(x-2*b+a)*500],m&n&o&(len(self.prev)==2)),agg(x,m&~n),agg(b,n&~m)]
  self.prev=(self.prev+[(x,m)])[-2:]
  signal=((torch.tensor(q,dtype=torch.float32)-self.mean)/self.std).clamp(-8,8)
  z,self.h=self.net.gru(self.net.enc(signal)[None,None,:],self.h)
  return (self.net.out(z[0,0])*self.scale).numpy()
if __name__=='__main__':
 for k in ['object','camera']:
  d=np.load(k+'test.npz')
  mask=np.unpackbits(d['m'][:300],axis=1).astype(bool);xy=(d['v']@d['R'][:300].transpose(0,2,1))[:,:,:2]
  tracker=MotionTracker();out=np.stack([tracker.step(x,m) for x,m in zip(xy,mask)])
  u=torch.tensor(np.load(k+'testXY.npz')['x'][:300])
  expected=tracker.net(((u-tracker.mean)/tracker.std).clamp(-8,8)[None]).detach()[0]*tracker.scale
  err=np.max(abs(expected.numpy()-out));print(k,err);assert err<1e-6
