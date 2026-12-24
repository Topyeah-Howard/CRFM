import pandas as pd,numpy as np
def load(i):
 a=pd.read_csv(f'new/{i}.csv');a['motion']=['object','camera'][i%2];a['id']=i//2
 assert (a.groupby(['epoch','turn']).size()==10).all() and len(a)==600
 return a
d=pd.concat([load(i) for i in range(168)])
d['bucket']=pd.cut(d.angle,[0,30,60,90],include_lowest=True,labels=['0-30','30-60','60-90'])
a=d.groupby(['motion','id','turn','bucket'],observed=False).size()
print('min windows across model x motion x turn x angle',a.min(),flush=True)
assert len(a)==84*2*6*3 and a.min()>0 and d.supervised.min()>0
t=d.groupby(['motion','turn','bucket'],observed=False).size().unstack()
print(t);t.to_csv('coverage.csv')
d.to_csv('augmentation.csv.gz',index=False)
