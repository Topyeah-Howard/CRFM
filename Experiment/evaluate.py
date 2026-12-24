from feedback import *
from traits import names
import csv,sys
torch.set_grad_enabled(False)
tag=sys.argv[1]
net=Feedback()
if tag!='old':net.load_state_dict(torch.load(tag+'10.pt',weights_only=True))
net.eval()
q=np.load('long.npz')['inputs']
X=np.load('windows.npy')
def observe(t,d):
 a=t-60*d
 u=q[:,a:t].copy();u[:,0]=0;u[:,1,:28]=0
 st=X[:,a//60:a//60+max(1,d//4)*4:4] if d>=4 else np.zeros_like(X[:,:1])
 return encode(torch.tensor(u),torch.tensor(st))
def score(i,d,t,p,m,pred,a):
 ok=m[t-2]&m[t-1]&m[t]
 u=t[0]-a if d else t-a;delta=(pred[u-1]-pred[u-2])[ok].astype(float)
 truth=(p[t]-p[t-1])[ok].astype(float)
 coord=abs(pred[u-1]-p[t])[ok].astype(float)
 assert np.isfinite(delta).all()
 idx=i//2
 for j,axis in enumerate('XYZ'):
  x=delta[:,j];y=truth[:,j]
  f.writerow([tag,['object','camera'][i%2],idx,names[idx%4+4*int(idx//4%3!=0)],d,axis,len(x),(y!=0).sum(),(x*y>0).sum(),abs(abs(x)-abs(y)).sum(),abs(x-y).sum(),coord[:,j].sum()])
with open(tag+'.csv','w') as file:
 f=csv.writer(file);f.writerow('model motion id shape seconds axis n nonzero hits amp_sum delta_sum coord_sum'.split())
 for d in [1,2,4,8,12,0]:
  print(tag,d,flush=True)
  targets=np.arange(720,960,60) if d else np.arange(240,960)
  if d:
   pairs=[observe(t,d) for t in targets]
   H,S=[torch.stack(z,1) for z in zip(*pairs)]
  else:H,S=torch.load('te.pt',weights_only=True)
  for i in range(168):
   data=np.load(f'cache/te{i}.npz');p=data['p'];m=data['m']
   mode='live' if tag=='live' else tag
   if d:
    ix=targets[:,None]+np.arange(-d*60,0)
    preds,e=net.run(H[i],S[i],p[ix,:,:2],m[ix],mode)
    score(i,d,targets,p,m,preds.transpose(1,0,2,3),targets[0]-d*60)
   else:
    pred,e=net.run(H[i:i+1,:-1],S[i:i+1,:-1],p[None,:-1,:,:2],m[None,:-1],mode)
    score(i,0,targets,p,m,pred[0],0)
    if i<2 and tag=='live':np.save('sample%d.npy'%i,pred[0,239:])
