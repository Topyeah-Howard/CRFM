import os
from data import *
import ctypes as ct,sys,csv,hashlib
from pathlib import Path
opt=ct.CDLL(os.path.abspath('./refine.so')).optimize
opt.restype=None
opt.argtypes=[ct.c_int]*5+[ct.c_void_p]*5
def run(i):
 name='input/xyz'+i+'.npy'
 digest=lambda:hashlib.sha256(Path(name).read_bytes()).hexdigest()
 first=digest()
 x=np.load(name,mmap_mode='r')
 obs=np.load('input/obs'+i+'.npz')
 masks=obs['masks'];S=masks.shape[1];c=(S-1)/2;scale=c/float(obs['radius'])
 assert masks.shape==(len(x),S,S)
 model=np.load('motion'+i+'.npz');R,P,valid=[model[k] for k in ['R','P','valid']]
 split=int(.8*len(x))
 # Temporal blocks, representative closest to the block's mean viewing direction.
 refs=[]
 for group in np.array_split(np.arange(split),min(48,split)):
  d=R[group,2];refs.append(group[np.argmax(d@d.mean(0))])
 np.savetxt('views'+i+'.txt',refs,fmt='%d')
 out=Path('output'+i);out.mkdir(exist_ok=True)
 with open('audit'+i+'.csv','w') as file:
  w=csv.writer(file)
  w.writerow('frame raw_faces removed added bent before_now before_A before_B after_now after_A after_B original_vertices'.split())
  for t,v,f,ids,lines,extra in readbase(i):
   assert np.array_equal(x[t,ids],v[:len(ids)])
   allf=np.ascontiguousarray(np.vstack((f,extra)),dtype='i')
   assert allf.min()>=0 and allf.max()<len(v)
   center=v[allf].mean(1)
   # Only auxiliary face centres can bend. Estimate the correction from tracked reprojections.
   dz=np.zeros(len(v));dz[:len(ids)]=np.where(valid[ids],P[ids]@R[t,2]-v[:len(ids),2],0)
   center[:,2]+=dz[allf].mean(1)
   vertices=np.vstack([v,center])
   poses=np.concatenate([np.eye(3)[None],R[refs]@R[t].T])
   xy=np.ascontiguousarray((vertices@poses[:,:2].transpose(0,2,1))*[scale,-scale]+c,dtype='d')
   mask=np.ascontiguousarray(masks[[t]+refs],dtype='uint8')
   choice=np.zeros(len(allf),'i');log=np.zeros(6,'i')
   assert np.isfinite(xy).all()
   opt(S,len(poses),len(vertices),len(allf),len(f),*[a.ctypes.data for a in [xy,allf,mask,choice,log]])
   assert (log[3:]<=log[:3]).all()
   b=choice==2;bf=allf[b];idx=np.arange(len(bf))+len(v)
   vv=np.vstack((v,center[b]))
   ff=np.vstack([allf[choice==1]]+[np.c_[bf[:,j],bf[:,(j+1)%3],idx] for j in range(3)]).astype('i')
   assert np.array_equal(vv[:len(v)],v)
   np.savez(out/f'{t}.npz',v=vv,f=ff)
   if t==split:
    obj(out/'before.obj',v,f,ids,lines);obj(out/'after.obj',vv,ff,ids,lines)
   w.writerow([t,len(f),(choice[:len(f)]==0).sum(),(choice[len(f):]>0).sum(),sum(b),*log,len(ids)])
   if t%8==0:print(t,len(f),len(ff),log,flush=True)
 assert first==digest()
 print('verified',first)
if __name__=='__main__':run(sys.argv[1])
