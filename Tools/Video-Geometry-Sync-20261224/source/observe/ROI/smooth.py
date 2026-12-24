"""Local quadratic least-squares curve fit; split using fitted geometry,
but choose the original sample index for every retained vertex."""
import numpy as np,cv2 as cv
def smooth_batch(paths,eps,closed):
 if not paths:return []
 lengths=np.array([len(a) for a in paths])
 offsets=np.cumsum(lengths)-lengths
 a=np.concatenate(paths).reshape(-1,2).astype(np.float32)
 idx=np.arange(len(a));o=np.repeat(offsets,lengths);n=np.repeat(lengths,lengths)
 def at(j):
    return a[o+((idx-o+j)%n if closed else np.clip(idx-o+j,0,n-1))]
 if eps>=1:
    q=(7*a+6*(at(-1)+at(1))+3*(at(-2)+at(2))-2*(at(-3)+at(3)))/21
 else:q=(17*a+12*(at(-1)+at(1))-3*(at(-2)+at(2)))/35
 # Hard turns and end points are not rounded.
 u=a-at(-3);v=at(3)-a
 stop=(u*v).sum(1)<=0
 if not closed:stop|=(idx-o<3)|(idx-o>=n-3)
 q[stop]=a[stop]
 # Use exact source pixels for final token coordinates. The extra tiny
 # coordinate is not needed: indices come from a cyclic ordered lookup.
 out=[]
 for start,k in zip(offsets,lengths):
    x=q[start:start+k]
    if not closed:
        out.append(np.rint(cv.approxPolyDP(x,eps,False)).astype(np.int32))
    else:
        y=cv.approxPolyDP(x,eps,True).reshape(-1,2)
        lut={tuple(p):i for i,p in enumerate(x.tolist())}
        ix=sorted(set(lut[tuple(p)] for p in y.tolist()))
        out.append(ix)
 return out
