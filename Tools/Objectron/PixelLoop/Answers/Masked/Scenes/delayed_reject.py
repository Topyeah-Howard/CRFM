"""Hold out two separate clips to set a rejection margin for each test."""
from delayed_rank import views,weight,names,np
def metrics(rows,w0,w1):
    result=[]
    for a,x,valid in rows:
        if len(a)<3: continue
        pos=a[:,2]==1
        immediate=x[0]@w0
        future=x[1]@w1 if valid[1] else immediate
        line=[]
        for absent in [False,True]:
            order=np.argsort(immediate)
            pool=order[~pos[order]][:5] if absent else order[:5]
            for cost in [immediate,future]:
                ids=pool[cost[pool].argsort()]
                line.extend([cost[ids[1]]-cost[ids[0]],pos[ids[0]]])
        result.append(line)
    return np.array(result)
groups=[views(n) for n in names]
out=[]
for i,n in enumerate(names):
    cal=[(i+1)%6,(i+2)%6]
    train=sum([g for j,g in enumerate(groups) if j not in [i,*cal]],[])
    w=[weight(train,j) for j in [0,1]]
    cutoff=np.quantile(metrics(sum([groups[j] for j in cal],[]),*w)[:,[4,6]],.95,axis=0)
    r=metrics(groups[i],*w)
    acc=r[:,[0,2]]>cutoff
    out.append(np.c_[acc,acc*r[:,[1,3]],r[:,[4,6]]>cutoff])
r=np.vstack(out)
print('events',len(r),'accepted correct false-accept pairs (immediate,5 frames)',r.sum(0))
