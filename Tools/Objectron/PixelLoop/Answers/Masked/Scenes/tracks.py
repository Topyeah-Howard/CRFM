import numpy as np, cv2 as cv
from pixel_loop import refine
from evaluate import pairs
cv.setNumThreads(1)
engine=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
def measure(a,b,p,seed):
    p=p.astype('f')
    def lk(a,b,p,q):
        return cv.calcOpticalFlowPyrLK(a,b,p,q.copy(),winSize=(21,21),maxLevel=1,flags=cv.OPTFLOW_USE_INITIAL_FLOW)
    q,ok,_=lk(a,b,p,p+seed)
    back,valid,_=lk(b,a,q,p)
    fb=np.linalg.norm(back-p,axis=1)
    yi,xi=np.mgrid[-6:7:2,-6:7:2]
    grid=np.c_[xi.ravel(),yi.ravel()].astype('f')
    def patch(im,xy):
        return cv.remap(im,xy[:,None]+grid,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT101).astype('f')
    ref=patch(a,p)
    r=patch(b,p+seed)-ref
    s=patch(b,q)-ref
    z=np.column_stack([abs(r.mean(1)),r.std(1),abs(s.mean(1)),s.std(1),ref.std(1),fb,
                       np.linalg.norm(q-p-seed,axis=1),np.mean(abs(r),1),np.mean(abs(s),1)])
    good=(ok.ravel()*valid.ravel()>0)&(fb<1.2)&(z[:,6]<5)
    return z,q-p-seed,good
if __name__=='__main__':
    for name in ['47','28','39','new31','new4','new12']:
        rows=[]
        for j,(a,b,p,t) in enumerate(pairs("../../../"+name)):
            H,W=a.shape[:2]
            w,h=[round(i*640/max(H,W)) for i in (W,H)]
            def small(m): return cv.resize(m,(w,h),interpolation=cv.INTER_AREA)
            gray=[cv.cvtColor(f,cv.COLOR_BGR2GRAY) for f in (a,b)]
            flow=engine.calc(*map(small,gray),None)
            def at(f):
                return cv.remap(cv.resize(f,(W,H))*np.float32([W/w,H/h]),p.astype('f')[:,None],None,cv.INTER_LINEAR)[:,0]
            start=at(flow)
            u,v=[cv.cvtColor(small(f),cv.COLOR_BGR2YUV).astype('f') for f in (a,b)]
            for _ in range(3): flow=refine(u,v,flow)
            seed=at(flow)
            z,d,g=measure(*gray,p,seed)
            rows.append(np.c_[np.full(len(p),j),start,seed,z,d,g,t])
        np.save(name+'-tracks',np.vstack(rows))
        print(name,len(rows),flush=True)
