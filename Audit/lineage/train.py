from traits import *
torch.set_num_threads(1)
d=np.load('samples.npz');a=np.load('expand.npz');b=np.load('trainPlus.npz')
x=np.concatenate([d['x'][:384],np.load('jitter.npy')[:384],a['x'][:504],b['x']])
v=d['y'][:384];q=a['y'][:504]
c=np.r_[v[:,3]+2*v[:,4],v[:,3]+2*v[:,4],q[:,3]+2*q[:,4]+4*(q[:,5]>0),b['y'][:,5]].astype(int)
m=np.r_[v[:,2],v[:,2],q[:,2],b['y'][:,2]]
y=torch.tensor(labels(c,m));assert len(x)==3288
for seed in [317,318,319]:
 torch.manual_seed(seed)
 ck=torch.load(f'Plus{seed}_20.pt',map_location='cpu',weights_only=True)
 n=Traits(len(ck['mu']))
 r=n.load_state_dict({k:v for k,v in ck['model'].items() if k.startswith(('local.','history.','emb.'))},strict=False)
 assert all(k.startswith('head.') for k in r.missing_keys)
 with torch.no_grad():
  z=n.encode(((torch.tensor(x)-ck['mu'])/ck['scale']).clamp(-6,6))
 opt=torch.optim.AdamW(n.head.parameters(),lr=.003)
 for ep in range(10):
  for i in torch.randperm(len(x)).split(64):
   loss=nn.functional.binary_cross_entropy_with_logits(n.head(z[i]),y[i])
   opt.zero_grad();loss.backward();opt.step()
 torch.save(dict(model=n.state_dict(),mu=ck['mu'],scale=ck['scale']),f'Traits{seed}.pt')
 print(seed,loss.item())
