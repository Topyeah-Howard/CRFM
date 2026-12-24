from model import *
for tag in ['tr','te']:
 if tag=='tr':
  data=[(np.load('cache/tr%d.npz'%i)['inputs'],np.load('cache/tr%d.npz'%i)['x']) for i in range(168)]
  q,s=map(np.stack,zip(*data))
 else:
  d=np.load('long.npz');q,s=d['inputs'],d['x']
 h,f=encode(torch.tensor(q),torch.tensor(s))
 torch.save((h,f),tag+'.pt')
 print(tag,h.shape,f.shape,flush=True)
