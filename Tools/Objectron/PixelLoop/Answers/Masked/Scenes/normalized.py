"""Controlled persistent point drift at 5 Hz over 120 seconds."""
from autonomous import patches,cv,np
cv.setNumThreads(1)
rng=np.random.default_rng(81)
base=cv.GaussianBlur(rng.normal(size=(160,240)).astype('f'),(0,0),1.4)
base=130+base/base.std()*29
y,x=np.indices(base.shape,dtype='f')
for mode in [2]:
    start=None
    for step in range(601):
        t=step/5
        motion=np.float32([8*np.sin(.64*t),7*np.sin(.52*t)])
        im=cv.remap(base,x-motion[0],y-motion[1],cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)
        if mode>=1: im*=1+.17*np.sin(.8*t)
        if mode==2: im*=1-.5*np.clip((x+.2*y-134-115*np.sin(.42*t))/6,0,1)
        im=im.clip(0,255).astype('u1')
        raw=im
        f=im.astype("f")
        mu=cv.GaussianBlur(f,(0,0),2.5)
        hi=f-mu
        std=np.sqrt(cv.GaussianBlur(hi*hi,(0,0),3)+9)
        im=(128+36*hi/std).clip(0,255).astype("u1")
        if start is None:
            mask=np.zeros_like(im)
            mask[18:-18,18:-18]=255
            p=cv.goodFeaturesToTrack(raw,160,.01,8,mask=mask)[:,0]
            start=p.copy()
            initial=len(p)
            template,_=patches(im,p)
        else:
            q,s,_=cv.calcOpticalFlowPyrLK(prev,im,p,None,maxLevel=3)
            back,r,_=cv.calcOpticalFlowPyrLK(im,prev,q,None,maxLevel=3)
            a,_=patches(im,q)
            keep=(np.linalg.norm(back-p,axis=1)<1)&(s.ravel()*r.ravel()>0)&(abs(a-template).mean(1)<.85)
            p=q[keep]
            start=start[keep]
            template=(template+.04*(a-template))[keep]
            if not len(p):
                print(mode,'lost all at',t,flush=True)
                break
            if step in [50,150,300,600]:
                err=np.linalg.norm(p-start-motion,axis=1)
                print(mode,t,initial,len(p),np.median(err),np.percentile(err,95),sum(err<=1),flush=True)
        prev=im
