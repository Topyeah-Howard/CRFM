"""120 s planar stress tests with fixed feature identities."""
from group_flow import normalize,cv,np,lk
def warp(p,H):
    return cv.perspectiveTransform(p[:,None],H)[:,0]
def fit(p,q,ok):
    H,_=cv.findHomography(p[ok],q[ok],cv.RANSAC,.8)
    if H is None: raise RuntimeError('insufficient homography support')
    return warp(p,H)
def trial(seed):
    rng=np.random.default_rng(seed)
    base=cv.GaussianBlur(rng.normal(size=(160,240)).astype('f'),(0,0),1.4)
    base=130+base/base.std()*29
    y,x=np.indices(base.shape,dtype='f')
    errors=[]
    for j in range(601):
        t=j/5
        H=np.array([[1+.025*np.sin(t),.022*np.sin(.61*t),7*np.sin(.64*t)],
                    [.02*np.sin(.52*t),1+.02*np.sin(.5*t),6*np.sin(.52*t)],
                    [.00014*np.sin(.44*t),.00012*np.sin(t),1]])
        raw=cv.warpPerspective(base,H,(240,160),borderMode=cv.BORDER_REFLECT)
        raw*=1+.17*np.sin(.8*t)
        raw*=1-.5*np.clip((x+.2*y-134-115*np.sin(.42*t))/6,0,1)
        raw=raw.clip(0,255).astype('u1')
        im=normalize(raw)
        if not j:
            mask=np.zeros_like(raw)
            mask[26:-26,30:-30]=255
            start=cv.goodFeaturesToTrack(raw,120,.01,8,mask=mask)[:,0]
            pts=[start.copy() for _ in range(3)]
            anchors=[(im,start)]
        else:
            for i,p in enumerate(pts):
                q,ok=lk(prev,im,p)
                if i==0: pts[i]=np.where(ok[:,None],q,p)
                else: pts[i]=fit(p,q,ok)
            if j%10==0:
                votes=[pts[2]]
                for ref,refp in anchors:
                    q,ok=lk(ref,im,refp)
                    if ok.sum()>=40:
                        candidate=fit(refp,q,ok)
                        disagreement=np.linalg.norm(candidate-pts[2],axis=1)
                        residual=np.linalg.norm(candidate[ok]-q[ok],axis=1)
                        if np.percentile(disagreement,95)<1.5 and np.median(residual)<.45:
                            votes.append(candidate)
                pts[2]=np.median(votes,axis=0).astype('f')
                anchors=[anchors[0],(im,pts[2].copy())]
            errors.append(np.linalg.norm(np.stack(pts)-warp(start,H),axis=2))
        prev=im
    a=np.array(errors)
    print(seed,len(start),'mean',a.mean((0,2)),'p95',np.percentile(a,95,axis=(0,2)),'end',a[-1].mean(1),flush=True)
if __name__=='__main__':
    for seed in [81,82,83]: trial(seed)
