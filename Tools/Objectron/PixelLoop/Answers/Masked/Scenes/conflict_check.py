"""Remove each true candidate in turn and check collateral changes."""
from joint_return import groups,joint,weight,names,views,np
clips=[views(n) for n in names]
pool=[]
for i,n in enumerate(names):
    w=weight(sum(clips[:i]+clips[i+1:],[]),0)
    results=[]
    for xy,queries in groups(n,clips[i]):
        if len(queries)<2: continue
        x,d,y,gap=map(np.array,zip(*queries))
        costs=x@w
        full=np.stack(joint(xy,costs,d),axis=1)[:,[0,1,4]]
        for k,target in enumerate(y):
            keep=np.where(np.arange(len(xy))!=target)[0]
            if len(keep)<len(y): continue
            reduced=joint(xy[keep],costs[:,keep],d[:,keep])
            new=keep[np.stack(reduced,axis=1)[:,[0,1,4]]]
            other=(np.arange(len(y))!=k)[:,None]
            lost=((full==y[:,None])&(new!=y[:,None])&other).sum(0)
            gained=((full!=y[:,None])&(new==y[:,None])&other).sum(0)
            results.append(np.r_[lost,gained])
    a=np.vstack(results)
    print(n,len(a),a.sum(0))
    pool.append(a)
a=np.vstack(pool)
print('total',len(a),a.sum(0),'events losing at least one other correct match',(a[:,:3]>0).sum(0))
