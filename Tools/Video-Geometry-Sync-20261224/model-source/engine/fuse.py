import os
from data import *
import sys,ctypes as ct,hashlib
from pathlib import Path
opt=ct.CDLL(os.path.abspath('./fuse.so')).optimize
opt.restype=None
opt.argtypes=[ct.c_int]*5+[ct.c_void_p]*5
for i in sys.argv[1:]:
 model=np.load('motion'+i+'.npz');P,R=model['P'],model['R']
 a=np.load('pool'+i+'.npz');f=a['f'][a['count']>=2]
 obs=np.load('input/obs'+i+'.npz')
 idx=np.atleast_1d(np.loadtxt('views'+i+'.txt',dtype=int))
 mask=np.ascontiguousarray(obs['masks'][idx],dtype='uint8')
 S=mask.shape[1];c=(S-1)/2;scale=c/float(obs['radius'])
 xy=np.ascontiguousarray(P@R[idx,:2].transpose(0,2,1)*[scale,-scale]+c,dtype='d')
 assert f.min()>=0 and f.max()<len(P) and np.isfinite(xy).all()
 choice=np.zeros(len(f),'i');log=np.zeros(9,'i')
 opt(S,len(idx),len(P),len(f),0,*[v.ctypes.data for v in (xy,f,mask,choice,log)])
 assert (log[6:]<=log[3:6]).all()
 ids,keys=np.unique(f[choice==1].ravel(),return_inverse=True)
 points=P[ids];faces=keys.reshape(-1,3).astype('i')
 np.savez('history'+i+'.npz',points=points,faces=faces,track=ids)
 print(i,len(f),len(ids),len(faces),log,flush=True)
 X=np.load('input/xyz'+i+'.npy',mmap_mode='r')
 t,v,_,raw,lines,_=next(readbase(i))
 base=np.load(f'output{i}/{t}.npz')
 assert np.array_equal(base['v'][:len(raw)],X[t,raw])
 obj(f'Fusion-{i}.obj',np.vstack((base['v'],points@R[t].T)),np.vstack((base['f'],faces+len(base['v']))),raw,lines)
