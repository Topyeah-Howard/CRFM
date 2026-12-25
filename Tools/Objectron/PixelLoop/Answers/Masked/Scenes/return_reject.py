"""Missing-identity stress test. Select cutoffs on separate calibration videos."""
from return_rank import np,split,names,fit,transform
def metrics(rows,w):
    values=[]
    for a in rows:
        cost=transform(a)@w
        order=np.argsort(cost)
        neg=cost[order[a[order,2]==0]]
        if len(neg)<2: continue
        # Score separates the two best candidates. Repeat after removing truth.
        values.append([cost[order[1]]-cost[order[0]],a[order[0],2],neg[1]-neg[0]])
    return np.array(values)
groups=[split(np.load(n+'-return.npy')) for n in names]
outputs=[]
for i,test in enumerate(groups):
    cal=[(i+1)%6,(i+2)%6]
    train=sum([g for j,g in enumerate(groups) if j not in [i,*cal]],[])
    w=fit(train,list(range(11)))
    cutoff=np.quantile(metrics(sum([groups[j] for j in cal],[]),w)[:,2],.95)
    a=metrics(test,w)
    accept=a[:,0]>cutoff
    out=np.c_[accept,a[:,1]*accept,a[:,2]>cutoff,a[:,1]]
    print(names[i],len(out),round(cutoff,3),out.sum(0))
    outputs.append(out)
r=np.vstack(outputs)
print('total',len(r),r.sum(0),'precision',r[:,1].sum()/r[:,0].sum(),'coverage',r[:,0].mean(),'false accept',r[:,2].mean())
