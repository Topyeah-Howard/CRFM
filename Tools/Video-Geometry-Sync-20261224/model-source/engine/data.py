import numpy as np
def readbase(i):
 with open('base'+i+'.bin','rb') as f:
  def get(n,d='i'):return np.fromfile(f,d,int(n))
  while len(head:=get(5)):
   t,n,nf,npnt,nl=head
   v=get(3*n,'d').reshape(-1,3);faces=get(3*nf).reshape(-1,3)
   ids=get(npnt);lines=[get(get(1)[0]) for _ in range(nl)]
   ex=get(3*get(1)[0]).reshape(-1,3)
   yield t,v,faces,ids,lines,ex
def obj(path,v,f,ids,lines):
 with open(path,'w') as out:
  for j,p in enumerate(v):
   if j<len(ids):print('# source_id',ids[j],file=out)
   print('v',*p,file=out)
  for a in f:print('f',*(a+1),file=out)
  for a in lines:print('l',*(a+1),file=out)
