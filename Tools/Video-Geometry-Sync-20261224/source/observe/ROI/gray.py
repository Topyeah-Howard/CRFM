from smooth import smooth_batch
"""Grayscale cascade. Each level reads the same source frame. No gap filling."""
import cv2 as cv,numpy as np
# Gray contrast stretch using the frame histogram; preserve dark and light tails.
def contrast(g):
 h=np.bincount(g.ravel(),minlength=256).cumsum()
 lo,hi=np.searchsorted(h,[.01*g.size,.99*g.size])
 gain=min(2.5,max(1.18,255/max(hi-lo,1)))
 a=np.arange(256,dtype=float)
 # monotone piecewise linear, slope above 1 inside central range
 mid=(float(lo)+hi)/2
 span=min(102/gain,mid,255-mid)
 if span<=1:return g.copy()
 x0,x1=mid-span,mid+span
 lut=25+204*(a-x0)/(2*span)
 if (a<x0).any():lut[a<x0]=25*a[a<x0]/x0
 if (a>x1).any():lut[a>x1]=229+26*(a[a>x1]-x1)/(255-x1)
 return cv.LUT(g,np.rint(lut).clip(0,255).astype('uint8'))
def cycles(path):
 # Erase backtracking branches, split pinched contours into simple cycles.
 seen={}; stack=[]
 for p in path+[path[0]]:
    if p not in seen:
        seen[p]=len(stack);stack.append(p);continue
    i=seen[p]
    if len(stack)-i>=3:yield stack[i:]
    for v in stack[i+1:]:del seen[v]
    del stack[i+1:]
def fit(mask,eps,final):
 cs,tree=cv.findContours(mask,cv.RETR_CCOMP,cv.CHAIN_APPROX_NONE)
 fitted=np.zeros_like(mask);support=np.zeros_like(mask)
 paths=[];loops=[];groups=[]
 if tree is None:return fitted,support,paths,loops,groups
 if not final:
    # Keep open strokes for guiding the next level. A retraced border of
    # an open stroke is only a guide, never treated as a final loop.
    strokes=smooth_batch([c for c in cs if len(c)>=6],eps,False)
    cv.polylines(fitted,[c for c in strokes if len(c)>1],False,1,1,cv.LINE_8)
    return fitted,mask.copy(),paths,loops,groups
 rings=[]
 for c,meta in zip(cs,tree[0]):
    if meta[3]<0 or len(c)<6:continue
    pts=c[:,0,:].tolist()
    for ring in cycles([tuple(p) for p in pts]):
        if len(ring)<6:continue
        a=np.asarray(ring,dtype=np.int32)
        rings.append(a)
 # Final cleanup: retain only closed, nondegenerate cycles with observed support.
 for a,ix in zip(rings,smooth_batch(rings,eps,True)):
    if len(ix)<3:continue
    poly=a[ix]
    if cv.contourArea(poly)<3:continue
    q=np.concatenate((a,a[:ix[0]+1]))
    start=len(paths)
    for u,v in zip(ix,ix[1:]+[len(a)+ix[0]]):
        paths.append(q[u:v+1])
    groups.append((start,len(paths)))
    loops.append(poly)
    support[a[:,1],a[:,0]]=1
 if loops:cv.polylines(fitted,loops,True,1,1,cv.LINE_8)
 return fitted,support,paths,loops,groups

def cascade(frame):
 raw=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
 guide=None;stages=[]
 for j,(sigma,lo,hi,eps) in enumerate(((1.45,54,123,1.65),(.82,45,100,1.15),(0,36,82,.85))):
    g=contrast(cv.GaussianBlur(raw,(0,0),sigma) if sigma else raw)
    edge=cv.Canny(g,lo,hi,L2gradient=True)>0
    if guide is not None:
        # Higher precision contributes new edges. The coarse fit lowers the
        # threshold locally but can never supply missing current-frame pixels.
        near=cv.dilate(guide,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))>0
        weak=cv.Canny(g,lo*.5,hi*.55,L2gradient=True)>0
        edge |= near & weak
    edge=edge.astype('uint8')
    guide,support,paths,loops,groups=fit(edge,eps,j==2)
    stages.append((edge,guide,support))
 return stages,paths,loops,groups
