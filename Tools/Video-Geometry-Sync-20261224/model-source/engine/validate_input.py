import numpy as np
from zipfile import ZipFile
def require(a,reason):
 if not a: raise ValueError(reason)
x=np.load('input/xyz0.npy',mmap_mode='r',allow_pickle=False)
require(x.ndim==3 and x.shape[2]==3 and len(x)>=5 and x.shape[1]>=3 and x.dtype.str in ('<f4','<f8') and x.flags.c_contiguous,'Expected C-contiguous float XYZ [T,N,3] with >= 5 frames and >= 3 points')
with ZipFile('input/obs0.npz') as z:
 if 'guides.npy' in z.namelist():
  from sync2d import validate
  from pathlib import Path
  import json
  doc,rows=validate('input/obs0.npz',x)
  Path('input/links.json').write_text(json.dumps(doc,separators=(',',':')))
 else:
  require(set(z.namelist())=={'masks.npy','radius.npy'} and len(z.namelist())==2,'Unsupported observation NPZ schema')
 require(z.getinfo('masks.npy').file_size<=536870912 and z.getinfo('radius.npy').file_size<65536,'Observation NPZ exceeds size limit')
with np.load('input/obs0.npz',allow_pickle=False) as obs:
 m,r=obs['masks'],obs['radius']
 require(m.ndim==3 and m.shape[0]==len(x) and m.shape[1]==m.shape[2]>=2 and m.dtype.str in ('|u1','|b1') and m.flags.c_contiguous and m.max()<=1,'Expected frame-aligned C-contiguous square binary masks [T,S,S]')
 require(r.size==1 and r.dtype.str in ('<f4','<f8') and np.isfinite(r.item()) and r.item()>0,'radius must be a positive floating-point scalar')
for t,v in enumerate(x):
 ok=np.isfinite(v).all(1)
 require((ok|np.isnan(v).all(1)).all(),f'Frame {t+1} has partially finite coordinates; occluded points must use three NaNs')
 require(ok.sum()>=3 and np.linalg.matrix_rank(v[ok,:2].astype(float)-v[ok,:2].astype(float).mean(0))==2,f'Frame {t+1} has fewer than 3 valid non-collinear points')
print('INPUT',len(x),int(.8*len(x)),flush=True)
