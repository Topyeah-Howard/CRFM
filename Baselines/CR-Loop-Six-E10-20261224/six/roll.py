from paired_loader import *
import sys,pandas as pd
t=np.array([720,780,840,900]);b=np.repeat(t-120,2);e=(t[:,None]+[-1,0]).ravel()
rows=[]
for i in range(int(sys.argv[1]),168,4):
 with np.load('../CR-Loop/cache/te%d.npz'%i) as f:p,m=f['p'],f['m']
 ok=m[t-2]&m[t-1]&m[t];g=[];l=[];z=[]
 for j in range(4):
  mat=np.linalg.matrix_power(np.array([[0,-1,0],[1,0,0],[0,0,1]],'f'),j)
  a,x=Observations(p[600:900,:,:2]@mat[:2,:2].T,m[600:900]).windows(b-600,e-600,np.tile(np.arange(576),(8,1)))
  g.append(a);l.append(x);z.append(np.stack([p[t-1][ok],p[t][ok]])@mat.T)
 z=np.stack(z)
 for model,net in models.items():
  y,_,a=net(torch.tensor(np.stack(g)),torch.tensor(np.stack(l)),8)[-1]
  xyz=np.stack([u.reshape(4,2,576,3).transpose(0,2,1,3)[ok].transpose(1,0,2) for u in y.numpy()])
  aux=np.stack([u[1::2][ok]/32 for u in a.numpy()])
  vals=score(z,xyz[None],aux[None])
  for j in range(4):
   for k,ax in enumerate('XYZ'):
    rows.append([['object','camera'][i%2],i//2,90*j,model,ax,int(ok.sum()),*[v[0,j,k] for v in vals.values()]])
pd.DataFrame(rows,columns='motion id roll model axis n'.split()+list(vals)).to_csv('tmp/roll%s.csv'%sys.argv[1],index=False)
