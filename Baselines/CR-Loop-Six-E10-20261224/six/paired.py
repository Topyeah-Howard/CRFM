from network import *
from score import label,names
import os,sys,pandas as pd
torch.set_num_threads(1);torch.set_grad_enabled(False)
models={}
for model,path in [('old','baseline.pt'),('new','weights/E10.pt')]:
 net=Loop().eval();net.load_state_dict(torch.load(path,weights_only=True));models[model]=net
def score(p,y,a):
 tr=p[:,1]-p[:,0];nn=(tr!=0).sum(1)
 assert (nn>0).all()
 def avg(z):return z.mean(-2,dtype=float)
 vals={'pos':avg(abs(y[:,:,1]-p[:,1]))}
 for tag,q in [('coord',y[:,:,1]-y[:,:,0]),('aux',a)]:
  err=abs(abs(q)-abs(tr))
  vals[tag+'_dir']=100*(tr*q>0).sum(-2)/nn
  vals[tag+'_amp']=avg(err)
  vals[tag+'_hit']=100*((err<=.1*abs(tr))&(tr!=0)).sum(-2)/nn
 return vals
rows=[]
for i in range(int(sys.argv[1]),168,4):
 for rep in [0,1]:
  for angle in [15,45,75]:
   path=f'{i}_{rep}_{angle}.npz'
   with np.load('evalcache/'+path) as f:
    g,x,p,w,shape=[f[k] for k in ['g','x','p','w','shape']]
   if os.path.exists('../conditions/raw/'+path):
    with np.load('../conditions/raw/'+path) as f:
     assert np.array_equal(f['p'],p)
   for model,net in models.items():
    out=net(torch.from_numpy(g),torch.from_numpy(x),8)
    y=np.stack([r[0].numpy() for r in out])
    a=np.stack([r[2].numpy()[:,1] for r in out])/32
    assert np.isfinite(y).all() and np.isfinite(a).all()
    vals=score(p,y,a)
    for j in range(6):
     for k in [0,3,7]:
      for ia,ax in enumerate('XYZ'):
       rows.append([model,['object','camera'][i%2],i//2,names[int(shape)],rep,angle,label(w[j]),k+1,ax,p.shape[2],*[v[k,j,ia] for v in vals.values()]])
pd.DataFrame(rows,columns='model motion id shape rep angle turn k axis n'.split()+list(vals)).to_csv(f'tmp/paired{sys.argv[1]}.csv.gz',index=False)
