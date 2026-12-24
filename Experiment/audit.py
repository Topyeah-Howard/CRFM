from feedback import *
from longview import run
from inference import features2
from predict import predict
q=np.load('long.npz')['inputs'];X=np.load('windows.npy')
for i in range(2):
 x,m=run(i,True)
 t=900
 for d in [1,2,4,8,12]:
  a=t-60*d
  st,u=features2(x[a:t],m[a:t])
  z=q[i,a:t].copy();z[0]=0;z[1,:28]=0
  assert np.array_equal(z,u)
  if d>=4:assert np.array_equal(st,X[i,a//60:a//60+d//4*4:4])
 print('window checks',i,'OK')
