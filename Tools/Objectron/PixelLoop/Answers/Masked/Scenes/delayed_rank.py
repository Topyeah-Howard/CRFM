from return_rank import names,split,transform,fit,np,LogisticRegression
lags=[0,1,2,3,6]

def views(n):
    a=np.load(n+'-return.npy')
    blocks=split(a)
    b=np.load(n+'-delay.npy')
    assert len(b)==len(a)
    answer=[]
    for d,x in zip(np.split(b,np.cumsum([len(v) for v in blocks])[:-1]),blocks):
        f=np.log1p(np.maximum(d[:,:,:4],0)*[.1,3,.5,.5])
        f[:,:,3]=np.where(d[:,:,4]==1,f[:,:,3],4.)
        f=np.concatenate([f,d[:,:,4:5]],2)
        valid=d[:,:,5]==1
        f=np.where(valid[:,:,None],f,f[:,:1])
        feats=[np.c_[transform(x),f[:,:lag+1].mean(1)] for lag in lags]
        answer.append((x,feats,np.isfinite(d[0,:,0])))
    return answer

def weight(train,j):
    rows=[]
    for a,feats,_ in train:
        x=feats[j]
        pos=a[:,2]==1
        idx=np.unique(np.argsort(x,axis=0)[:5].ravel())
        rows.append(x[idx[~pos[idx]]]-x[pos])
    delta=np.vstack(rows)
    return LogisticRegression(fit_intercept=False,C=.25).fit(np.vstack([delta,-delta]),np.repeat([1,0],len(delta))).coef_[0]

def score(test,weights):
    rows=[]
    for a,features,available in test:
        costs=[transform(a)@weights[0]]+[x@w for x,w in zip(features,weights[1:])]
        order=costs[1].argsort()
        pool=order[:5]
        pos=a[:,2].argmax()
        hits=[int(costs[0].argmin()==pos)]
        for k,c in enumerate(costs[1:]):
            chosen=pool[c[pool].argmin()] if available[lags[k]] else order[0]
            hits.append(int(chosen==pos))
        rows.append([a[0,1],available[6],pos in pool,*hits])
    return np.array(rows)
def main():
    groups=[views(n) for n in names]
    pool=[]
    frozen=[]
    for i,n in enumerate(names):
        tr=sum(groups[:i]+groups[i+1:],[])
        w=[fit([v[0] for v in tr],list(range(11)))]+[weight(tr,j) for j in range(len(lags))]
        rows=score(groups[i],w)
        print(n,len(rows),rows[:,3:].sum(0),flush=True)
        pool.append(rows)
        frozen.append(score(groups[i],[w[0]]+[w[1]]*len(lags)))
    a=np.vstack(pool)
    print("fixed weights",np.vstack(frozen)[:,3:].sum(0))
    assert len(a)==555 and a[:,3].sum()==307
    for label,m in [('all',a[:,0]>0),('30+ gap',a[:,0]>=30),('full horizon',a[:,1]==1)]:
        b=a[m]
        print(label,len(b),'in pool',b[:,2].sum(),'hits',b[:,3:].sum(0),'rate',b[:,3:].mean(0).round(4))
        print('rescued',b[b[:,4]==0,5:].sum(0),'lost',(1-b[b[:,4]==1,5:]).sum(0))
if __name__=='__main__': main()
