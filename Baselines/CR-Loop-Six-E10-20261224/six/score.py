import numpy as np,pandas as pd,os
from motion_long import motion,Rot
names=['Square Prism','Hollow Square Prism','Cylinder','Hollow Cylinder','Rounded Box','Square Torus','Spheroid','Circular Torus']
def label(w):
 j=np.argmax(abs(w))
 return 'XYZ'[j]+('+' if w[j]>0 else '-')
def metrics(p,y,a):
 # p [2,N,3] and y [K,2,N,3]
 tr=p[1]-p[0];nn=np.count_nonzero(tr,axis=0)
 pos=abs(y[:,1]-p[1])
 def avg(z):return z.mean(axis=-2,dtype=float)
 out={'pos':avg(pos),'pos05':100*avg(pos<=.05),'true_amp':np.broadcast_to(avg(abs(tr)),(len(y),3))}
 for tag,q in [('coord',y[:,1]-y[:,0]),('aux',a)]:
  err=abs(abs(q)-abs(tr))
  out[tag+'_dir']=100*(tr*q>0).sum(1)/nn
  out[tag+'_amp']=avg(err)
  out[tag+'_hit']=100*((err<=.1*abs(tr))&(tr!=0)).sum(1)/nn
  out[tag+'_joint']=100*((err<=.1*abs(tr))&(tr*q>0)).sum(1)/nn
 return out
def read(i):
 path='../head_check/tmp/r%d.npz'%i
 if os.path.exists(path):return np.load(path)
 from network import Observations,Loop,torch
 torch.set_num_threads(1);torch.set_grad_enabled(False)
 net=Loop().eval();net.load_state_dict(torch.load('../CR-Loop/weights/E10.pt',weights_only=True))
 f=np.load('../CR-Loop/cache/te%d.npz'%i);p,m=f['p'],f['m']
 t=np.array([720,780,840,900])
 e=(t[:,None]+[-1,0]).ravel();b=np.repeat(t-120,2)
 g,x=Observations(p[...,:2],m).windows(b,e,np.tile(np.arange(576),(8,1)))
 ok=m[t-2]&m[t-1]&m[t]
 y,_,a=net(torch.from_numpy(g),torch.from_numpy(x),8)[-1]
 return dict(ids=np.c_[np.zeros(ok.sum()),t[np.where(ok)[0]]],prev=p[t-1][ok],truth=p[t][ok],y={(7,1):y.numpy().reshape(4,2,576,3).transpose(0,2,1,3)[ok]},aux={(7,1):a.numpy()[1::2][ok]/32})
def legacy():
 rows=[]
 for m,kind in enumerate(['object','camera']):
  R=motion(kind,960,73.)[0]@Rot.from_euler('zyx',[22,-37,17],degrees=True).as_matrix()
  for idx in range(84):
   i=idx*2+m;shape=names[idx%4+4*int(idx//4%3!=0)]
   d=read(i);y=d['y'][7,1];a=d['aux'][7,1]
   for t in [720,780,840,900]:
    sel=d['ids'][:,1]==t
    p=np.stack([d['prev'][sel],d['truth'][sel]])
    vals=metrics(p,y[sel].transpose(1,0,2)[None],a[sel][None])
    w=Rot.from_matrix(R[t]@R[t-1].T).as_rotvec()
    for j,axis in enumerate('XYZ'):
     rows.append(dict(motion=kind,shape=shape,id=idx,frame=t,angle=np.rad2deg(np.arccos(abs(R[t-1,2,2]))),turn=label(w),axis=axis,n=sel.sum(),**{key:v[0,j] for key,v in vals.items()}))
 df=pd.DataFrame(rows);df.to_csv('original.csv',index=False,encoding='utf-8-sig')
 if os.path.exists('../head_check/Head-Scores.csv'):
  base=pd.read_csv('../head_check/Head-Scores.csv').query('seconds==2 and k==8')
  for _,r in base.iterrows():
   z=df[(df.motion==r.motion)&(df.axis==r.axis)]
   for tag in ['aux','coord']:
    assert abs(np.average(z[tag+'_dir'],weights=z.n)-r[tag+'_dir_pct'])<1e-6
    assert abs(np.average(z[tag+'_amp'],weights=z.n)-r[tag+'_amp_mae'])<1e-7
 return df
def expanded():
 rows=[]
 for i in range(168):
  for rep in [0,1]:
   for angle in [15,45,75]:
    with np.load(f'raw/{i}_{rep}_{angle}.npz') as f:
     p,y,a,w,shape=[f[key] for key in ['p','xyz','aux','w','shape']]
    assert len(set(label(v) for v in w))==6
    for b in range(6):
     vals=metrics(p[b],y[:,b],a[:,b])
     for k in range(8):
      for j,axis in enumerate('XYZ'):
       rows.append(dict(motion=['object','camera'][i%2],shape=names[int(shape)],id=i//2,rep='AB'[rep],angle=angle,turn=label(w[b]),k=k+1,axis=axis,n=p.shape[2],**{key:v[k,j] for key,v in vals.items()}))
 d=pd.DataFrame(rows)
 d.to_csv('matched.csv.gz',index=False,float_format='%.9g')
if __name__=='__main__':
 legacy();expanded()
