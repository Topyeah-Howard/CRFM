from predict import predict
from longview import run
import numpy as np,multiprocessing as mp,csv
def one(i):
 x,m=run(i,True)
 x[~m]=np.nan
 # predict without reading any 3D file
 pred=predict(x[:-1].copy(),m[:-1].copy())
 rev=predict(x[:0:-1].copy(),m[:0:-1].copy())
 d=np.load('cache/te%d.npz'%i);p=d['p'];assert np.array_equal(d['m'],m)
 rows=[]
 for kind,y,z,v in [('normal',pred,p,m),('reverse',rev,p[::-1],m[::-1])]:
  valid=v[238:-2]&v[239:-1];triple=valid&v[240:]
  for maskname,ok in [('all',valid),('visible',triple)]:
   actual=(z[240:]-z[239:-1])[ok].astype(float)
   for name,da,err in [('network',(y[239:]-y[238:-1])[ok],(y[239:]-z[240:])[ok]),('lag',(z[239:-1,:,:2]-z[238:-2,:,:2])[ok],(z[239:-1,:,:2]-z[240:,:,:2])[ok])]:
    assert np.isfinite(da).all()
    for j in range(da.shape[1]):
     a=actual[:,j];b=da[:,j].astype(float)
     rows.append([i//2,['object','camera'][i%2],kind,maskname,name,'XYZ'[j],len(a),(a!=0).sum(),(a*b>0).sum(),abs(abs(a)-abs(b)).sum(),abs(err[:,j].astype(float)).sum()])
 return rows
if __name__=='__main__':
 with mp.Pool(5) as pool,open('recheck.csv','w') as o:
  w=csv.writer(o);w.writerow('id motion order mask method axis n nonzero hits amp coord'.split())
  for a in pool.imap(one,range(168)):w.writerows(a);o.flush()
