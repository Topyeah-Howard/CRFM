"""Cross-fit a separate reliability model on present and missing identities."""
from joint_return import groups,weight,names,views,np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def samples(x,w):
    score=x@w
    order=score.argsort()[:3]
    a,b=order[:2]
    return np.r_[score[b]-score[a],score[order[-1]]-score[a],score[a],
                 x[a],x[b]-x[a]],a

def training(clips,idx):
    # Keep each calibration clip out of its own ranker's fit.
    rows=[]
    for i in idx:
        w=weight(sum([clips[j] for j in idx if j!=i],[]),0)
        for a,feat,_ in clips[i]:
            x=feat[0]
            v,k=samples(x,w)
            rows.append(np.r_[v,a[k,2]])
            if len(x)>2:
                v,_=samples(x[a[:,2]==0],w)
                rows.append(np.r_[v,0])
    data=np.vstack(rows)
    return make_pipeline(StandardScaler(),LogisticRegression(C=.08,max_iter=500)).fit(data[:,:-1],data[:,-1])

thresholds=[.1,.25,.5,.75,.9]
def choose(x,w,model):
    v,ids=map(np.array,zip(*(samples(f,w) for f in x)))
    priority=model.predict_proba(v)[:,1]
    out=np.full((len(x),len(thresholds)),-1,int)
    used=set()
    for i in np.argsort(-priority):
        if ids[i] not in used:
            used.add(ids[i])
            out[i,priority[i]>=thresholds]=ids[i]
    return out

def main():
    clips=[views(n) for n in names]
    rng=np.random.default_rng(43)
    stats=[]
    stress=[]
    for i,n in enumerate(names):
        idx=[j for j in range(6) if j!=i]
        model=training(clips,idx)
        w=weight(sum([clips[j] for j in idx],[]),0)
        for xy,queries in groups(n,clips[i]):
            perm=rng.permutation(len(xy))
            x,d,y,gap=map(np.array,zip(*(queries[k] for k in rng.permutation(len(queries)))))
            y=np.argsort(perm)[y]
            x=x[:,perm]
            full=choose(x,w,model)
            stats.append((full>=0,full==y[:,None],gap))
            if len(y)<2 or len(y)>=len(xy): continue
            for k,target in enumerate(y):
                keep=np.where(np.arange(len(xy))!=target)[0]
                pred=choose(x[:,keep],w,model)
                new=np.r_[keep,-1][pred]
                other=np.arange(len(y))!=k
                previously=(full==y[:,None])&other[:,None]
                lost=previously&(new!=y[:,None])
                stress.append(np.stack([new[k]>=0,lost.any(0),lost.sum(0),
                                 (lost&(new>=0)).sum(0),previously.sum(0)]))
        print(n,'done',flush=True)
    acc,hit,gap=map(np.concatenate,zip(*stats))
    assert len(hit)==555 and len(stress)==509
    counts=np.sum(stress,axis=0)
    print('threshold accepted correct precision longCorrect falseAccept collateralEvents lost wrongAmongLost exposed')
    for j,t in enumerate(thresholds):
        print(t,acc[:,j].sum(),hit[:,j].sum(),round(hit[:,j].sum()/acc[:,j].sum(),4),hit[gap>=30,j].sum(),*counts[:,j])
if __name__=='__main__': main()
