"""Isolate the local fit using synthetic motion observations on two planes."""
from group_flow import estimate,np
rng=np.random.default_rng(123)
for gap in [0,.5,1,2,4]:
    rows=[]
    for j in range(30):
        p=rng.uniform([0,0],[640,360],(600,2))
        x=rng.uniform([0,0],[640,360],(600,2))
        def field(coord):
            u,v=coord.T
            return np.c_[2+.003*u-.005*v+gap*(u>320),.004*v-.002*u]
        target=field(x)
        seed=target+rng.normal(0,.35,x.shape)
        flow=field(p)+rng.normal(0,.15,p.shape)
        pred,good=estimate(p,flow,x)
        use=good&(np.linalg.norm(pred-seed,axis=1)<1.5)
        revised=seed+.5*(pred-seed)*use[:,None]
        rows.append(np.c_[abs(x[:,0]-320)<12,use,np.linalg.norm(seed-target,axis=1),np.linalg.norm(revised-target,axis=1)])
    a=np.vstack(rows)
    for edge in [0,1]:
        r=a[a[:,0]==edge]
        print(gap,edge,len(r),r[:,1:].mean(0))
