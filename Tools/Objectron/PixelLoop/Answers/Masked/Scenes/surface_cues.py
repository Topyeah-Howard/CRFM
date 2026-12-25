from group_flow import cv,np,normalize,lk,estimate,cKDTree

def patch(im,p):
    y,x=np.mgrid[-4:5:2,-4:5:2]
    return cv.remap(im,p.astype('f')[:,None]+np.c_[x.ravel(),y.ravel()].astype('f'),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT).astype('f')

def cues(now,prev,x):
    a,b=normalize(cv.cvtColor(now,cv.COLOR_BGR2GRAY)),normalize(cv.cvtColor(prev,cv.COLOR_BGR2GRAY))
    # Use identical luminance rounding as group_flow when supplied separately.
    return measure(a,b,now,x)

def measure(a,b,now,x):
    p=cv.goodFeaturesToTrack(a,600,.01,7)[:,0]
    q,g=lk(a,b,p)
    p,f=p[g],(q-p)[g]
    assert len(p)>=10
    pred,good=estimate(p,f,x)
    d,j=cKDTree(p).query(x,k=10)
    u=x.astype('f')
    v,s,_=cv.calcOpticalFlowPyrLK(a,b,u,None,maxLevel=2)
    back,r,_=cv.calcOpticalFlowPyrLK(b,a,v,None,maxLevel=2)
    shift=v-u
    fb=np.linalg.norm(back-u,axis=1)
    fb[(s*r).ravel()==0]=100
    diff=abs(patch(a,u)-patch(b,v)).mean(1)
    colors=cv.cvtColor(now,cv.COLOR_BGR2YUV)
    ca=patch(colors,u).mean(1)
    cb=patch(colors,p).mean(1)[j]
    gap=abs(cb-ca[:,None])
    flow=f[j]
    dist=np.linalg.norm(flow-shift[:,None],axis=2)
    spread=np.linalg.norm(flow-np.median(flow,axis=1)[:,None],axis=2)
    pair=np.stack([d,gap[:,:,0],gap[:,:,1:].sum(2),dist,spread],axis=2)
    occ=np.c_[fb,diff,dist.min(1),np.median(dist,axis=1),spread.mean(1)]
    return pair,occ,flow,p[j]-x[:,None],pred,good
