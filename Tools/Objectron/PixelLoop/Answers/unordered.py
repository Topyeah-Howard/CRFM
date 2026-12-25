"""Fit two footprints from unordered shadow multiplicities only."""
import numpy as np
from scipy.special import expit
from scipy.optimize import least_squares
from stress import scene


def fit(p,count):
    cloud = np.repeat(p,count,axis=0)
    if len(cloud)<8:
        return None
    center = cloud.mean(0)
    val,axes = np.linalg.eigh(np.cov(cloud.T))
    radius = np.sqrt(len(cloud)*16/len(p)/(2*np.pi))
    delta = max(.12,np.sqrt(val[1]-val[0]))*axes[:,1]
    def residual(z):
        circles = z.reshape(2,3)
        dist = np.linalg.norm(p[:,None]-circles[:,:2],axis=2)
        return expit((circles[:,2]-dist)/.045).sum(1)-count
    guess = np.r_[center+delta,radius,center-delta,radius]
    result = least_squares(residual,guess,max_nfev=35)
    return result.x.reshape(2,3)[:,:2]


def error(a,b):
    def angles(q):
        return np.arctan2(q[:,1],q[:,0])
    def cost(q):
        return np.degrees(abs(np.angle(np.exp(1j*(angles(q)-angles(b)))))).mean()
    return min(cost(a),cost(a[::-1]))


if __name__=='__main__':
    rows = []
    for seed in range(54000,54400):
        p,_,s,foot,r,lights,gap,m = scene(seed,4,0)
        h = gap+r
        target = (foot-lights[:,:2])*h/(lights[:,2:]-h)
        if np.linalg.norm(target,axis=1).min()<=.05:
            continue
        # Exact blocked fraction only. No per-light masks in fitting.
        count = (s>0).astype(int)+(s>=1-1e-8).astype(int)
        centers = fit(p,count)
        if centers is None:
            continue
        pooled = (p[count>0].mean(0)-foot)[None].repeat(2,0)
        rows.append([(count==2).sum()/(count>0).sum(),error(pooled,target),
                     error(centers-foot,target)])
    rows = np.array(rows)
    for name,part in [('all',rows),('separate',rows[rows[:,0]==0]),
                      ('moderate',rows[(rows[:,0]>0)&(rows[:,0]<.5)]),
                      ('high',rows[rows[:,0]>=.5])]:
        print(name,len(part),part[:,1:].mean(0))
