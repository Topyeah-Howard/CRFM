from model import *
import ctypes as ct
step=ct.CDLL('./step.so').step
step.restype=None
class Feedback(nn.Module):
 def __init__(self):
  super().__init__()
  self.old=Coordinate('gated')
  self.old.load_state_dict(torch.load('gated10.pt',weights_only=True))
  self.old.requires_grad_(False)
  self.modulate=nn.Sequential(nn.Linear(75,64),nn.SiLU(),nn.Linear(64,55))
  nn.init.zeros_(self.modulate[-1].weight);nn.init.zeros_(self.modulate[-1].bias)
 def adjust(self,h,s,e):
  g=2*torch.sigmoid(self.modulate(torch.cat((h,s,e),-1)))
  structure=s*g[...,48:]
  return self.old.out(h*self.old.weights(h,structure)*g[...,:48])*self.old.scale
 @torch.no_grad()
 def run(self,h,s,x,m,mode='live'):
  B,T,N=m.shape
  assert x.shape==(B,T,N,2) and h.shape==(B,T,48) and s.shape==(B,T,7)
  state=np.zeros((B,9+16*N));state[:,:9]=np.eye(3).reshape(9)
  e=torch.zeros(B,20);history=[];outs=[]
  for a in range(0,T,30):
   j=slice(a,a+30);h0=h[:,j];s0=s[:,j];n=h0.size(1)
   u=e[:,None].expand(B,n,20);history.append(u)
   w=self.adjust(h0,s0,u) if mode!='old' else self.old.out(h0*self.old.weights(h0,s0))*self.old.scale
   D=rotation(w.double()).contiguous().numpy()
   uv=np.ascontiguousarray(x[:,j],'f');v=np.ascontiguousarray(m[:,j],'u1')
   p=np.empty((*v.shape,3),'f');stats=np.zeros((B,11))
   step(B,n,N,*[ct.c_void_p(b.ctypes.data) for b in (D,uv,v,p,state,stats)])
   outs.append(p)
   if mode=='live':
    r=stats[:,1:]/stats[:,:1].clip(1);r[:,8:]=np.sqrt(r[:,8:])
    r=torch.tensor(np.arcsinh(300*r),dtype=torch.float32)
    e=torch.cat([r,.8*e[:,10:]+.2*r],1)
  return np.concatenate(outs,1),torch.cat(history,1)
