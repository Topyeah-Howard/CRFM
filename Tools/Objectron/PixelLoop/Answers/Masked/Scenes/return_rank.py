"""Hold one video out. Input features never include AR IDs or candidate index."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from calibrate import names
def split(a):
    return np.split(a,np.where(np.diff(a[:,0]))[0]+1)
def transform(a):
    return np.log1p(a[:,3:]*np.array([.1,3,.1,.5,.5,.1,.1,.1,.1,.1,.1]))
def fit(train,cols):
    rows=[]
    for a in train:
        x=transform(a)[:,cols]
        pos=a[:,2].astype(bool)
        assert pos.sum()==1
        # Hard negatives closest in either location or appearance.
        indices=np.unique(np.argsort(x,axis=0)[:5].ravel())
        rows.append(x[indices[~pos[indices]]]-x[pos])
    delta=np.vstack(rows)
    return LogisticRegression(fit_intercept=False,C=.25).fit(np.vstack([delta,-delta]),np.repeat([1,0],len(delta))).coef_[0]
def run():
    groups=[split(np.load(n+'-return.npy')) for n in names]
    results=[]
    for i,(name,test) in enumerate(zip(names,groups)):
        train=sum(groups[:i]+groups[i+1:],[])
        variants=[[0,1,3],[0,1,3,4],list(range(11))]
        weights=[fit(train,col) for col in variants]
        scores=[]
        for a in test:
            x=transform(a)
            cost=np.column_stack([x[:,:5]]+[x[:,c]@w for c,w in zip(variants,weights)])
            best=cost.argmin(0)
            hit=a[best,2]
            margin=np.diff(np.sort(cost[:,-1])[:2])[0]
            scores.append(np.r_[a[0,1],margin,hit])
        r=np.array(scores)
        print(name,len(r),r[:,2:].sum(0).astype(int))
        results.append(r)
    r=np.vstack(results)
    assert len(r)==555 and r[:,2].sum()==171 and r[:,3].sum()==154
    for label,m in [('all',r[:,0]>=10),('10-25',r[:,0]<30),('30+',r[:,0]>=30),('margin>=2',r[:,1]>=2)]:
        print(label,m.sum(),r[m,2:].sum(0).astype(int),r[m,2:].mean(0).round(4))
if __name__=='__main__': run()
