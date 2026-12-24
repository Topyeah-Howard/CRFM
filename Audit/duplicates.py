import numpy as np,hashlib
def summary(k):
 s=set()
 for i in range(168):
  p=np.load(f'cache/{k}{i}.npz')['p']
  for q in p:s.add(hashlib.sha256(q.tobytes()).digest())
 return s
a,b=summary('tr'),summary('te')
print('Distinct train and test coordinate frames, shared exact frames:',len(a),len(b),len(a&b))
