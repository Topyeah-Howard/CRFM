"""Estimate in-plane support from observed corner correspondences, never depth."""
import numpy as np,cv2 as cv

def support(a,b,region):
    p=cv.goodFeaturesToTrack(a,maxCorners=256,qualityLevel=.02,minDistance=5,
        mask=cv.dilate(region.astype('u1'),np.ones((5,5),'u1')),blockSize=5)
    if p is None or len(p)<5:return None
    opt=dict(winSize=(19,19),maxLevel=3,criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT,30,.001))
    q,v,_=cv.calcOpticalFlowPyrLK(a,b,p,None,**opt)
    r,w,_=cv.calcOpticalFlowPyrLK(b,a,q,None,**opt)
    good=(v[:,0]!=0)&(w[:,0]!=0)&(np.linalg.norm(p-r,axis=2)[:,0]<.75)
    if good.sum()<5:return None
    x=p[good,0];y=q[good,0]
    # Fit a shared image-plane motion only when most corners support it.
    A,inlier=cv.estimateAffinePartial2D(x,y,method=cv.RANSAC,ransacReprojThreshold=1)
    if A is None or not np.isfinite(A).all() or inlier.sum()<max(5,len(x)*.8):return None
    # Subpixel intensity alignment on this subject. Reject divergent refinement.
    A=A.astype('f')
    try:
        corr,B=cv.findTransformECC(a,b,A.copy(),cv.MOTION_EUCLIDEAN,
            (cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT,12,1e-6),
            cv.dilate(region.astype('u1'),np.ones((7,7),'u1')),3)
        residual=np.linalg.norm(cv.transform(x[:,None],B)[:,0]-y,axis=1)
        if corr>.95 and (residual<1).sum()>=len(x)*.8:return B
    except cv.error:
        pass
    return A
