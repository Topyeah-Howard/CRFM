"""Compare hard assignments and selective, mutually checked anchors."""
from joint_return import groups,joint,weight,names,views,np,centers,assign
levels=[0,.5,1,2,3]

def decide(xy,cost,d):
    n,m=cost.shape
    rows=np.arange(n)
    independent=cost.argmin(1)
    unique=assign(cost)
    old=joint(xy,cost,d)[4]
    margin=np.diff(np.sort(cost,axis=1)[:,:2],axis=1).ravel()
    adjusted=cost.copy()
    if n>1 and np.linalg.matrix_rank(xy-xy.mean(0))==2:
        pred=(centers(xy,d[:,:,0])+centers(xy,d[:,:,1]))/2
        resid=xy[independent]-pred
        distance=np.linalg.norm(pred[:,None]-pred,axis=2)
        disagreement=np.linalg.norm(resid[:,None]-resid,axis=2)
        reliable=(margin>=1)&(independent==unique)&(np.linalg.norm(resid,axis=1)<25)
        local=(distance>2)&(distance<180)
        corroborated=(local&(disagreement<3+.06*distance)&reliable[None,:]).any(1)
        anchor=reliable&corroborated
        for i in np.where(~anchor)[0]:
            ids=np.where(local[i]&anchor)[0]
            if len(ids)<2: continue
            dist=distance[i,ids]
            w=np.exp(-dist/100)*np.minimum(1,margin[ids]/3)
            delta=xy[:,None]-pred[i]-resid[ids]
            penalty=np.linalg.norm(delta,axis=2)/(3+.06*dist)
            adjusted[i]+=np.minimum(2,penalty)@w/max(1,w.sum())
    def acceptance(c,choice):
        rest=c.copy()
        rest[rows,choice]=np.inf
        return rest.min(1)-c[rows,choice]
    results=[old,unique,assign(adjusted)]
    for threshold in levels[1:]:
        # Refuse ambiguous claims before allocating candidates. No forced runners-up.
        for scores in [cost,adjusted]:
            best=scores.argmin(1)
            strength=acceptance(scores,best)
            pick=np.full(n,-1,int)
            used=set()
            for i in np.argsort(-strength):
                if strength[i]>=threshold and best[i] not in used:
                    pick[i]=best[i]
                    used.add(best[i])
            results.append(pick)
    return np.column_stack(results)

def main():
    clips=[views(n) for n in names]
    rng=np.random.default_rng(43)
    stats=[]
    stress=[]
    for i,n in enumerate(names):
        w=weight(sum(clips[:i]+clips[i+1:],[]),0)
        for xy,queries in groups(n,clips[i]):
            perm=rng.permutation(len(xy))
            x,d,y,gap=map(np.array,zip(*(queries[k] for k in rng.permutation(len(queries)))))
            y=np.argsort(perm)[y]
            xy,d,cost=xy[perm],d[:,perm],x[:,perm]@w
            full=decide(xy,cost,d)
            stats.append((full>=0,full==y[:,None],gap))
            if len(y)<2 or len(y)>=len(xy): continue
            for k,target in enumerate(y):
                keep=np.where(np.arange(len(xy))!=target)[0]
                pred=decide(xy[keep],cost[:,keep],d[:,keep])
                new=np.r_[keep,-1][pred]
                other=np.arange(len(y))!=k
                previously=(full==y[:,None])&other[:,None]
                lost=previously&(new!=y[:,None])
                stress.append(np.stack([new[k]>=0,lost.any(0),lost.sum(0),
                                 (lost&(new>=0)).sum(0),previously.sum(0)]))
    acc,hit,gap=map(np.concatenate,zip(*stats))
    assert len(hit)==555 and hit[:,0].sum()==318 and len(stress)==509
    counts=np.sum(stress,axis=0)
    assert counts[1,0]==18
    print('mode accepted correct precision longCorrect falseAccept collateralEvents lost wrongAmongLost exposed')
    modes=['old','unique','checked']+[str(v)+s for v in levels[1:] for s in ['-plain','-checked']]
    for j,mode in enumerate(modes):
        print(mode,acc[:,j].sum(),hit[:,j].sum(),round(hit[:,j].sum()/acc[:,j].sum(),4),hit[gap>=30,j].sum(),*counts[:,j])
if __name__=='__main__': main()
