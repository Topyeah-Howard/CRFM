import sys,numpy as np
from scipy.spatial import Delaunay
for i in sys.argv[1:]:
 x=np.load('input/xyz'+i+'.npy',mmap_mode='r')
 m=np.load('motion'+i+'.npz')
 usable=m['valid'];n=int(len(x)*.8)
 T=[]
 for a in x[:n]:
  ids=np.flatnonzero(usable&np.isfinite(a).all(1))
  if len(ids)>=3:T.append(np.sort(ids[Delaunay(a[ids,:2]).simplices],axis=1))
 faces,count=np.unique(np.vstack(T),axis=0,return_counts=True)
 order=np.argsort(-count,kind='stable')
 print(i,len(faces),np.quantile(count,[0,.25,.5,.75,1]),flush=True)
 np.savez('pool'+i+'.npz',f=faces[order].astype('i'),count=count[order])
