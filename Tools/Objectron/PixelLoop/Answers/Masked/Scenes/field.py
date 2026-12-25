"""Run from PixelLoop directory with PYTHONPATH=."""
import numpy as np,cv2 as cv
import camera,base64,io
from pathlib import Path
from evaluate import pairs
from pixel_loop import refine

cv.setNumThreads(1)
camera.w=np.load(io.BytesIO(base64.b64decode(Path(__file__).with_name('camera.b64').read_bytes())))
values,gains=np.meshgrid(np.arange(256)/255,np.linspace(.7,1.3,121))
linear=values**2.2
lut=camera.predict(np.stack([linear,linear,gains,np.ones_like(gains)],-1))*255
engine=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
allrows=[]
for name in ['47','28','39','new31','new4','new12']:
    rows=[]
    for now,prev,xy,target in pairs(name):
        H,W=now.shape[:2]
        w,h=[round(i*640/max(H,W)) for i in (W,H)]
        def small(a): return cv.resize(a,(w,h),interpolation=cv.INTER_AREA)
        a,b=[cv.cvtColor(small(f),cv.COLOR_BGR2YUV).astype('f') for f in (now,prev)]
        seed=engine.calc(*[small(cv.cvtColor(f,cv.COLOR_BGR2GRAY)) for f in (now,prev)],None)
        y,x=np.indices((h,w),dtype='f')
        warped=cv.remap(b,np.dstack([x,y])+seed,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT101)
        def avg(m): return cv.blur(m,(31,31))
        ratio=((avg(a[:,:,0])+8)/(avg(warped[:,:,0])+8))**2.2
        idx=np.rint((ratio.clip(.7,1.3)-.7)*200).astype(int)
        fields=[seed]
        for method in ['base','analytic','learned']:
            aa=a.copy()
            if method!='base':
                v=warped[:,:,0]
                if method=='analytic': delta=v*((.7+.005*idx)**(1/2.2)-1)
                else:
                    vi=v.astype(int)
                    delta=lut[idx,vi]-lut[60,vi]
                aa[:,:,0]-=delta
            f=seed
            for _ in range(3): f=refine(aa,b,f)
            fields.append(f)
        def score(f):
            d=cv.resize(f,(W,H))*np.float32([W/w,H/h])
            p=cv.remap(d,xy.astype('f')[:,None,:],None,cv.INTER_LINEAR)[:,0]
            return np.linalg.norm(p-target,axis=1)
        rows.append(np.stack(list(map(score,fields)),axis=1))
    e=np.vstack(rows)
    allrows.append(e)
    print(name,len(rows),len(e),e.mean(0),np.percentile(e,95,axis=0),flush=True)
e=np.vstack(allrows)
print('pooled',len(e),e.mean(0),np.percentile(e,95,axis=0))
