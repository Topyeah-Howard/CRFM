from feedback import *
import time,sys
tag=sys.argv[1]
torch.manual_seed(317);clock=time.time()
H,S=torch.load('tr.pt',weights_only=True)
net=Feedback()
opt=torch.optim.AdamW(net.modulate.parameters(),lr=.002)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,10,eta_min=.0001)
perms=torch.stack([torch.randperm(576) for i in range(168)])
for ep in range(1,11):
 costs=[]
 for pair in torch.randperm(84).split(4):
  ids=(pair[:,None]*2+torch.arange(2)).flatten()
  data=[np.load(f'cache/tr{i}.npz') for i in ids.tolist()]
  p=np.stack([d['p'] for d in data]);m=np.stack([d['m'] for d in data])
  h=H[ids,:-1];s=S[ids,:-1]
  if tag=='live':_,e=net.run(h,s,p[:,:-1,:,:2],m[:,:-1])
  else:e=torch.zeros(*h.shape[:2],20)
  v=perms[ids,(ep-1)*58:ep*58].numpy()
  y=torch.tensor(np.stack([b[:,k] for b,k in zip(p,v)]));mask=torch.tensor(np.stack([b[:,k] for b,k in zip(m,v)]))
  w=net.adjust(h,s,e)
  pred=decode(w,y[:,:-1,:,:2],mask[:,:-1])
  ok=mask[:,60:]&mask[:,59:-1]&mask[:,58:-2]
  truth=y[:,60:];pr=pred[:,59:]
  delta=(pr-pred[:,58:-1])[ok];actual=(truth-y[:,59:-1])[ok]
  l=((pr-truth)[ok]/.14).square().mean()+((delta-actual)/.025).square().mean()
  assert torch.isfinite(l)
  opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
  costs.append(l.item())
 sched.step()
 torch.save(net.state_dict(),tag+str(ep)+'.pt')
 print(tag,ep,np.mean(costs),time.time()-clock,flush=True)
