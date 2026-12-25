"""Nested clip holdout. Audit residuals of the frozen winning candidate."""
from reliability import samples,views,weight,names,np,groups
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from functools import lru_cache
from itertools import combinations
clips=[views(n) for n in names]
cues=['gap','gallery','crowding','position','texture','context','reverse','survival','drift','appearance','persistence']
@lru_cache(None)
def rank(ids):
    return weight(sum([clips[i] for i in ids],[]),0)
@lru_cache(None)
def calibration(i,ids):
    w=rank(ids)
    rows=[]
    for a,feat,_ in clips[i]:
        x=feat[0]
        v,k=samples(x,w)
        rows.append(np.r_[v,a[k,2]])
        if len(x)>2:
            v,_=samples(x[a[:,2]==0],w)
            rows.append(np.r_[v,0])
    return np.vstack(rows)

def evaluate(i,ids):
    data=np.vstack([calibration(j,tuple(k for k in ids if k!=j)) for j in ids])
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.08,max_iter=500)).fit(data[:,:-1],data[:,-1])
    w=rank(ids)
    rows=[]
    offset=0
    for xy,events in gallery[i]:
        v,k=map(np.array,zip(*(samples(q[0],w) for q in events)))
        scores=model.predict_proba(v)[:,1]
        used=set()
        confirmed=set()
        for j in np.argsort(-scores):
            if scores[j]>=.5 and k[j] not in used:
                used.add(k[j])
                confirmed.add(j)
        for j,(_,_,target,gap) in enumerate(events):
            if j in confirmed or scores[j]<.1: continue
            a,x,avail=clips[i][offset+j]
            p=k[j]
            f=x[0][p]
            delay=raw[i][offset+j][p]
            alive=delay[2,5]==1
            d=delay[2] if alive else delay[0]
            z=[np.log(gap),np.log(len(a)),np.log1p(np.sort(np.linalg.norm(xy-xy[p],axis=1))[1]),
               f[4],f[0],f[9],f[14],float(alive),np.log1p(d[2])-np.log1p(delay[0,2]),
               np.log1p(d[0])-np.log1p(delay[0,0]),float(alive and (x[2]@w).argmin()==p)]
            rows.append([scores[j],float(target==p),*z])
        offset+=len(events)
    return np.asarray(rows)

def audit(train,test):
    # Select a single residual predictor by improvement across held-out training clips.
    def apply(tr,te):
        x=tr[:,2:]
        mu=x.mean(0)
        sd=x.std(0).clip(.01)
        u=((x-mu)/sd).clip(-3,3)
        v=((te[:,2:]-mu)/sd).clip(-3,3)
        r=tr[:,1]-tr[:,0]
        beta=(u.T@(r-r.mean()))/(np.sum(u*u,axis=0)+40)
        base=(te[:,0]+r.mean()).clip(0,1)
        return base,(base[:,None]+v*beta).clip(0,1)
    gains=[]
    for i,te in enumerate(train):
        b,p=apply(np.vstack(train[:i]+train[i+1:]),te)
        gains.append(((b-te[:,1])**2).mean()-((p-te[:,1,None])**2).mean(0))
    gains=np.asarray(gains)
    idx=np.argmax(gains.mean(0))
    b,p=apply(np.vstack(train),test)
    accept=gains[:,idx].mean()>.001 and (gains[:,idx]>0).sum()>=3
    return cues[idx] if accept else 'none',np.c_[test[:,1],test[:,0],b,p[:,idx] if accept else b]

if __name__=='__main__':
    gallery=[list(groups(n,clips[i])) for i,n in enumerate(names)]
    raw=[np.split(np.load(n+'-delay.npy'),np.cumsum([len(a) for a,_,_ in clips[i]])[:-1]) for i,n in enumerate(names)]
    allrows=[]
    for i,n in enumerate(names):
        ids=tuple(j for j in range(6) if j!=i)
        train=[evaluate(j,tuple(k for k in ids if k!=j)) for j in ids]
        cue,r=audit(train,evaluate(i,ids))
        print(n,len(r),cue,((r[:,1:]-r[:,:1])**2).mean(0),flush=True)
        allrows.append(r)
    a=np.vstack(allrows)
    assert len(a)==305
    print('pooled',len(a),int(a[:,0].sum()),((a[:,1:]-a[:,:1])**2).mean(0))
    for m in [22,50,100]:
        print('top',m,[int(a[np.argsort(-p)[:m],0].sum()) for p in a[:,1:].T])
