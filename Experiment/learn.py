import torch,numpy as np,sys,time
from torch import nn
torch.set_num_threads(1)
K=['object','camera']
class Direction(nn.Module):
 def __init__(self,n):
  super().__init__()
  self.enc=nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Linear(64,48),nn.SiLU())
  self.gru=nn.GRU(48,48,batch_first=True)
  self.out=nn.Linear(48,3)
 def forward(self,x):
  h,_=self.gru(self.enc(x));return self.out(h)
def run(tag,seed):
 torch.manual_seed(seed);prefix=tag+str(seed)
 def get(mode,name):return torch.tensor(np.stack([np.load(k+mode+tag+'.npz')[name] for k in K]))
 if tag in ['Aug','Roll']:
  def merge(name):return torch.tensor(np.stack([np.load(k+'train'+t+'.npz')[name] for t in ['XY','Rev'] for k in K]))
  x,y=merge('x'),merge('w')
  if tag=='Roll':
   from rotfunc import rotate
   xs=[];ys=[]
   for _ in range(4):
    xs.append(x);ys.append(y)
    x=torch.tensor(np.stack([rotate(a.numpy()) for a in x]))
    y=y[:,:,[1,0,2]]*torch.tensor([-1.,1.,1.])
   x=torch.cat(xs);y=torch.cat(ys)
 else:x=get('train','x');y=get('train','w')
 mean=x[:,2:].mean((0,1));std=x[:,2:].std((0,1)).clamp_min(1e-6)
 scale=y.square().mean((0,1)).sqrt()
 x=((x-mean)/std).clamp(-8,8);y=y/scale
 net=Direction(x.size(2));opt=torch.optim.AdamW(net.parameters(),lr=.003)
 clock=time.time()
 for ep in range(1,11):
  ids=torch.randperm(len(x)*150);ls=[]
  for group in ids.split(len(x)*6):
   v=group//150;i=group%150*120
   t=i[:,None]+torch.arange(120)
   pred=net(x[v[:,None],t]);idx=(t>=2)&(t<17999)
   a=pred[idx];b=y[v[:,None],t.clamp_max(17998)][idx]
   cost=(a-b).square().mean()+.12*torch.nn.functional.softplus(-5*a*b.sign()).mean()
   opt.zero_grad();cost.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step();ls.append(cost.item())
  print(prefix,ep,np.mean(ls),time.time()-clock,flush=True)
  torch.save(dict(net=net.state_dict(),mean=mean,std=std,scale=scale),prefix+'_'+str(ep)+'.pt')
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
