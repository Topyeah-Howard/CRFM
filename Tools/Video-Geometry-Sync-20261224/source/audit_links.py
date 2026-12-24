import numpy as np,sys
from e10_input import *
def audit(root):
 root=Path(root)
 for p in sorted((root/'model').glob('*.npz')):
  src=root/'e10'/p.name
  if not src.is_file():src=root/'native'/p.name
  x,m=load_e10(src)
  with np.load(root/'meta'/p.name) as meta:
   frames,times=meta['frame'],meta['seconds']
  seen=0;count=0
  for k,row in enumerate(iter_model_observations(p)):
   assert np.array_equal(row['uv'],x[k],equal_nan=True) and np.array_equal(m[k],row['visible'])
   assert row['frame']==frames[k] and row['seconds']==times[k]
   assert np.array_equal(row['outline_px'],outline_xy(root,row['owner'],frames[k]))
   assert np.array_equal(row['structure_px'],structure_xy(root,row['owner'],frames[k]))
   for i,j,path in row['links']:
    assert m[k,i] and m[k,j] and row['kind'][i]==row['kind'][j]==2
    assert np.array_equal(np.rint(row['xy_px'][[i,j]]),path[[0,-1]])
    assert (np.abs(np.diff(path,axis=0)).max(axis=1)==1).all()
    count+=1
   seen+=1
  assert seen==len(x)
  print(p.name,'synchronous frames',seen,'observed links',count)
if __name__=='__main__':audit(sys.argv[1])
