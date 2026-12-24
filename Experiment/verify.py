from predict import *
from longview import run
from fast import project
for i in range(2):
 x,m=run(i,True);x[~m]=np.nan
 pred=predict(x[:-1],m[:-1])
 for n in [60,243,518]:
  short=predict(x[:n],m[:n])
  err=np.nanmax(abs(pred[:n]-short));print(i,n,err);np.testing.assert_allclose(pred[:n],short,atol=2e-6,equal_nan=True)
 ref=np.load('sample%d.npy'%i)
 err=np.nanmax(abs(pred[239:]-ref));print('cached',i,err)
 np.testing.assert_allclose(pred[239:],ref,atol=2e-5,equal_nan=True)
