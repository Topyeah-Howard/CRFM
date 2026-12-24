import os
from data import *
import sys,ctypes as ct,hashlib
from pathlib import Path
opt=ct.CDLL(os.path.abspath('./clean.so')).optimize
opt.restype=None
opt.argtypes=[ct.c_int]*5+[ct.c_void_p]*5
for i in sys.argv[1:]:
 R=np.load('motion'+i+'.npz')['R']
 hist=np.load('history'+i+'.npz');P=hist['points'];faces=hist['faces']
 obs=np.load('input/obs'+i+'.npz');M=obs['masks']
 idx=np.atleast_1d(np.loadtxt('views'+i+'.txt',dtype=int))
 S=M.shape[1];c=(S-1)/2;scale=c/float(obs['radius'])
 X=np.load('input/xyz'+i+'.npy',mmap_mode='r')
 audit=[];out=Path('selected'+i);out.mkdir(exist_ok=True)
 for t,v,_,raw,lines,_ in readbase(i):
  base=np.load(f'output{i}/{t}.npz');b=base['v'];bf=base['f']
  vv=np.vstack((b,P@R[t].T))
  f=np.vstack((bf,faces+len(b))).astype('i')
  mask=np.ascontiguousarray(M[np.r_[t,idx]],dtype='uint8')
  A=np.concatenate((np.eye(3)[None],R[idx]@R[t].T))
  xy=np.ascontiguousarray(vv@A[:,:2].transpose(0,2,1)*[scale,-scale]+c,dtype='d')
  choice=np.zeros(len(f),'i');log=np.zeros(9,'i')
  assert f.min()>=0 and f.max()<len(vv) and np.isfinite(xy).all()
  opt(S,len(A),len(vv),len(f),len(bf),*[a.ctypes.data for a in (xy,f,mask,choice,log)])
  assert (log[6:]<=log[3:6]).all() and (log[3:6]<=log[:3]).all()
  assert np.array_equal(vv[:len(raw)],X[t,raw])
  np.save(out/f'{t}.npy',choice.astype(bool))
  audit.append([t,len(bf),choice[:len(bf)].sum(),len(faces),choice[len(bf):].sum(),*log])
  if t==int(.8*len(X)):obj(f'Filtered-{i}.obj',vv,f[choice==1],raw,lines)
  if t%8==0:print(i,t,*audit[-1][1:],flush=True)
 np.savetxt(f'cleanup{i}.csv',audit,fmt='%d',delimiter=',',header='frame,prior,kept_prior,history,kept_history,start0,startA,startB,mid0,midA,midB,end0,endA,endB',comments='')
