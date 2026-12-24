import numpy as np,csv
from predict import predict
from longview import run
from traits import names
def diff(a,b):
 assert np.array_equal(np.isnan(a),np.isnan(b))
 return np.nanmax(abs(a-b))
with open('probes.csv','w') as file:
 w=csv.writer(file);w.writerow(['id','shape','motion','hidden','future','permutation'])
 for i in range(16):
  x,m=run(i,True);x=x[:490];m=m[:490]
  y=predict(x,m)
  rng=np.random.default_rng(300+i)
  bad=x.copy();bad[~m]=rng.normal(size=bad[~m].shape)*1e5
  a=diff(y,predict(bad,m))
  bad=x.copy();bad[317:]=x[317:,::-1]*.75
  b=diff(y[:317],predict(bad,m)[:317])
  j=rng.permutation(576)
  c=diff(y[:,j],predict(x[:,j],m[:,j]))
  w.writerow([i//2,names[i//2],['object','camera'][i%2],a,b,c]);file.flush()
