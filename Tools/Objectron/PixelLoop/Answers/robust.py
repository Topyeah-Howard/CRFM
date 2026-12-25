import numpy as np
from scipy.spatial import cKDTree
from learn_pair import example, predict, error


def clean(p,n):
    out = n.copy()
    for k in [2,1]:
        idx = np.flatnonzero(n>=k)
        pts = p[idx]
        support = cKDTree(pts).query_ball_point(pts,.32,return_length=True)
        out[idx[support<4]] = k-1
    if (out>0).sum()<3:
        return n
    return out


if __name__=='__main__':
    rng = np.random.default_rng(317)
    with np.load('pair.npz') as archive:
        w = dict(archive)
    rows = []
    for seed in range(82000,82400):
        q,n,t = example(seed)
        if np.linalg.norm(t,axis=1).min()<=.05:
            continue
        noisy = n.copy()
        idx = rng.choice(len(n),8,replace=False)
        noisy[idx] = np.where(n[idx]==0,1,n[idx]-1)
        rows.append([error(predict(q,m,w),t) for m in (n,clean(q,n),noisy,clean(q,noisy))])
    print(len(rows),'clean raw/filtered and noisy raw/filtered',np.mean(rows,axis=0))
