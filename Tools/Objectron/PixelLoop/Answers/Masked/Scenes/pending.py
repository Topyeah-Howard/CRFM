"""Causal selective promotion of pending return queries."""
from reliability import training,samples,groups,weight,views,names,np
from delayed_rank import lags
levels=[.5,.4,.3]
def bins(x,visible,w,model,frozen=False):
    if frozen: x=np.repeat(x[:1],len(x),axis=0)
    n=len(x)
    v,idx=map(np.array,zip(*(samples(z,w) for horizon in x for z in horizon)))
    score=model.predict_proba(v)[:,1].reshape(n,-1)
    ids=idx.reshape(n,-1)
    def allocate(priority,threshold):
        out=np.full(len(priority),-1,int)
        used=set()
        for i in np.argsort(-priority):
            k=ids[0,i]
            if priority[i]>=threshold and k not in used:
                out[i]=k
                used.add(k)
        return out
    initial=allocate(score[0],.5)
    pending=(initial<0)&(score[0]>=.1)
    pool=np.argsort(x[0]@w,axis=1)[:,:5]
    states=[initial]
    times=[]
    for threshold in levels:
        out=initial.copy()
        used=set(out)
        delay=np.zeros(len(out),int)
        for j in range(2,n):
            for i in np.argsort(-score[j]):
                k=ids[j,i]
                if not pending[i] or out[i]>=0 or k in used or k not in pool[i]: continue
                if not visible[i,k,lags[j]]: continue
                if ids[j-1,i]!=k or min(score[j-1,i],score[j,i])<threshold: continue
                out[i]=k
                delay[i]=lags[j]*5
                used.add(k)
        assert np.all(out[initial>=0]==initial[initial>=0])
        assert len(np.unique(out[out>=0]))==sum(out>=0)
        states.extend([out,allocate(score[0],threshold)])
        times.append(delay)
    states.append(allocate(score[0],.1))
    return np.column_stack(states),pending,np.column_stack(times),score[0]

def main(frozen=False):
    clips=[views(n) for n in names]
    rng=np.random.default_rng(43)
    stats=[]
    stress=[]
    for i,name in enumerate(names):
        other=[j for j in range(6) if j!=i]
        model=training(clips,other)
        w=weight(sum([clips[j] for j in other],[]),0)
        visibility=np.load(name+'-delay.npy')[:,:,5]==1
        offset=0
        for xy,queries in groups(name,clips[i]):
            m=len(queries)
            perm=rng.permutation(len(xy))
            order=rng.permutation(m)
            batch=clips[i][offset:offset+m]
            x=np.array([[item[1][j] for item in batch] for j in range(len(lags))])[:,order][:,:,perm]
            y=np.argsort(perm)[np.array([q[2] for q in queries])[order]]
            assert np.allclose(x[0],np.array([q[0] for q in queries])[order][:,perm])
            start=int(batch[0][0][0,0])
            assert start==offset
            if offset==0:
                lookup=np.split(visibility,np.cumsum([len(v[0]) for v in clips[i]])[:-1])
            vis=np.stack([lookup[offset+k] for k in order])[:,perm]
            offset+=m
            full,pending,delay,s=bins(x,vis,w,model,frozen)
            hit=full==y[:,None]
            stats.append((full>=0,hit,pending,delay,s))
            if m<2 or m>=len(xy): continue
            for k,target in enumerate(y):
                keep=np.flatnonzero(np.arange(len(xy))!=target)
                pred=bins(x[:,:,keep],vis[:,keep],w,model,frozen)[0]
                new=np.r_[keep,-1][pred]
                lost=hit&(new!=y[:,None])&(np.arange(m)[:,None]!=k)
                stress.append(np.stack([new[k]>=0,lost.any(0),lost.sum(0),(lost&(new>=0)).sum(0)]))
        print(name,'done',flush=True)
    acc,hit,pending,delay,s=map(np.concatenate,zip(*stats))
    assert len(hit)==555 and len(stress)==509 and acc[:,0].sum()==116 and hit[:,0].sum()==103
    print('initial confirmed pending unknown',acc[:,0].sum(),pending.sum(),sum(s<.1))
    counts=np.sum(stress,axis=0)
    print('mode accepted correct precision falseAccept collateralEvents losses wrongAmongLost')
    for j,label in enumerate(['base','time50','instant50','time40','instant40','time30','instant30']):
        print(label,acc[:,j].sum(),hit[:,j].sum(),round(hit[:,j].sum()/acc[:,j].sum(),4),*counts[:,j])
        if j%2:
            d=delay[:,j//2]
            print('promotion by delay',[(t,int(sum(d==t)),int(sum(hit[:,j]&(d==t)))) for t in [10,15,30]])
            # Equal promotion budget among pending queries, using immediate confidence only.
            pool=np.flatnonzero(pending&acc[:,-1])
            chosen=pool[np.argsort(-s[pool])[:sum(d>0)]]
            print('instant same budget',len(chosen),hit[chosen,-1].sum())
if __name__=="__main__":
    import sys
    main("--frozen" in sys.argv)
