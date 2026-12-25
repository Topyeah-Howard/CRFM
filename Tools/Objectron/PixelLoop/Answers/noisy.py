import numpy as np
from learn_pair import example, predict, error, fit
rng = np.random.default_rng(317)
with np.load('pair.npz') as archive:
    w = dict(archive)
rows = []
for seed in range(81000,81200):
    q,n,t = example(seed)
    if np.linalg.norm(t,axis=1).min()<=.05:
        continue
    noisy = n.copy()
    idx = rng.choice(len(n),8,replace=False)
    noisy[idx] = np.where(n[idx]==0,1,n[idx]-1)
    rows.append([error(method(q,a),t) for a in (n,noisy)
                 for method in (lambda p,c:predict(p,c,w),fit)])
print(len(rows), 'clean learned fit, noisy learned fit',np.mean(rows,axis=0))
