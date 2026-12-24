from bind_train import *
import sys,time
seed=int(sys.argv[1]);method=sys.argv[2];torch.manual_seed(seed)
X,Y=dataset();tr=Y[:,7]==0;val=Y[:,7]==1;J=torch.tensor(np.load('jitter.npy'));mask=tr[:len(J)]
x=torch.cat([X[tr],J[mask]]);y=torch.cat([Y[tr],Y[:len(J)][mask]])
net,ck=restore(f'Bound{seed}_10.pt')
def norm(x):return ((x-ck['mu'])/ck['scale']).clamp(-6,6)
with torch.no_grad():
 p0,c0,e0=net(norm(x))
if method=='Plus':
 a=np.load('trainPlus.npz');extra=torch.tensor(a['x']);target=torch.tensor(a['y']).long()
 assert len(extra)==2016 and torch.isfinite(extra).all()
else:
 ids=(y[:,5]>=4).nonzero().flatten()
 # match number of extra exposures by class and source id with unchanged original inputs
 ids=torch.repeat_interleave(ids,torch.tensor([12,6,3,3])[y[ids,5]-4])
 extra=x[ids];target=y[ids]
assert len(extra)==2016
X1=torch.cat([x,extra]);Y1=torch.cat([y,target])
a=norm(X1);w=Y1[:,5].bincount().float().reciprocal()
opt=torch.optim.AdamW(net.parameters(),lr=.00075)
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,10,eta_min=.00008)
start=time.time()
for ep in range(11,21):
 net.train();losses=[]
 for ix in torch.randperm(len(a)).split(64):
  b=Y1[ix];p,c,e=net(a[ix]);rigid=b[:,2]==0
  loss=F.cross_entropy(c,b[:,5],weight=w)+F.cross_entropy(p[:,:3],b[:,2])+2*F.binary_cross_entropy_with_logits(p[:,3:5],b[:,3:5].float())
  if rigid.any():loss+=F.binary_cross_entropy_with_logits(p[rigid,5],torch.full_like(p[rigid,5],.5))
  old=ix<len(x)
  if old.any():
   loss+=.15*F.mse_loss(c[old],c0[ix[old]])+.05*F.mse_loss(p[old],p0[ix[old]])
  opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
  losses.append(loss.item())
 sched.step()
 net.eval()
 with torch.no_grad():
  em=net(a)[2];centers=F.normalize(torch.stack([em[Y1[:,5]==i].mean(0) for i in range(8)]))
  _,c,e=net(norm(X[val]));dist=1-(centers[c.argmax(1)]*e).sum(1)
  torch.save(dict(model=net.state_dict(),centers=centers,threshold=torch.quantile(dist,.95),mu=ck['mu'],scale=ck['scale']),f'{method}{seed}_{ep}.pt')
 print(method,seed,ep,np.mean(losses),time.time()-start,flush=True)
if method=='Plus' and seed==317:
 bank=torch.load('ObservationBank.pt',weights_only=True)
 stat=torch.cat([extra.mean(1),extra.std(1)],1)
 bank['lib']=torch.cat([bank['lib'],(stat-bank['mu'])/bank['scale']])
 vstat=torch.cat([X[val].mean(1),X[val].std(1)],1)
 bank['limit']=torch.quantile(torch.cdist((vstat-bank['mu'])/bank['scale'],bank['lib']).min(1).values,.95)
 torch.save(bank,'PlusBank.pt')
