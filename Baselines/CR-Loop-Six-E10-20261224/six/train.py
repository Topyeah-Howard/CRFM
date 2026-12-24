from network import *
import time,os
from torch.nn import functional as F
torch.manual_seed(317);torch.set_num_threads(2)
start=time.time()
os.makedirs('weights',exist_ok=True)
net=Loop()
print('parameters',sum(a.numel() for a in net.parameters()),flush=True)
opt=torch.optim.AdamW(net.parameters(),lr=.003)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,10,eta_min=.00025)
def native(i):
 with np.load('../CR-Loop/bank/%d.npz'%i) as f:
  ix=np.argsort(~f['ok'],axis=1,kind='stable')[:,:40];j=np.arange(len(ix))[:,None]
  return f['g'],f['x'].transpose(0,2,1,3)[j,ix].transpose(0,2,1,3),f['y'].transpose(0,2,1,3)[j,ix].transpose(0,2,1,3),f['ok'][j,ix]
def read(i):
 old=native(i)
 with np.load('new/%d.npz'%i) as f:
  return tuple(np.concatenate((a.reshape(10,32,*a.shape[1:]),f[n].reshape(10,60,*a.shape[1:])),1).reshape(920,*a.shape[1:]) for n,a in zip(['g','x','y','ok'],old))
G=torch.empty(168*920,2,161)
X=torch.empty(168*920,2,40,21)
Y=torch.empty(168*920,2,40,3)
W=torch.empty(168*920,40,dtype=torch.bool)
for i in range(168):
 for dst,src in zip([G,X,Y,W],read(i)):dst[i*920:(i+1)*920]=torch.from_numpy(src)
print("loaded",W.shape,W.sum().item(),flush=True)
def labels(i):
 c=i%4+4*(i//4%3!=0);tube=c<4;r=c%4>=2
 return [c%2,tube,tube or not r,not tube or r]
tags=torch.tensor([labels(i//2) for i in range(168)],dtype=torch.float)
def loss(out):
 p,s,m=out
 de=(p[:,1]-p[:,0])*32
 tr=(y[:,1]-y[:,0])*32
 pos=((p-y)*sc).square().mean((1,3))
 change=(de-tr).square().mean(-1)
 aux=(m[:,1]-tr).square().mean(-1)
 cat=F.binary_cross_entropy_with_logits(s[:,1],tag,reduction='none').mean(-1)
 return ((pos+0.22*change+.2*aux+.08*cat)*w).sum()/w.sum()
sc=torch.tensor([32.,32.,2.])
for ep in range(10):
 costs=[]
 for step,b in enumerate(torch.randperm(84*92).split(8)):
  ids=(b[:,None]//92*2+torch.arange(2)).flatten()
  ix=ids*920+ep*92+(b%92).repeat_interleave(2)
  g,x,y,w=G[ix],X[ix],Y[ix],W[ix]
  tag=tags[ids,None].expand(-1,w.size(1),-1)
  k=[1,2,4,8][(step+ep)%4]
  out=net(g,x,k)
  l=.25*loss(out[0])+.75*loss(out[-1])
  opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opt.step()
  costs.append(l.item())
 sched.step()
 torch.save(net.state_dict(),f'weights/E{ep+1:02}.pt')
 print(ep+1,np.mean(costs),round(time.time()-start,2),flush=True)
