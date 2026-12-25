"""Appearance matching across gaps in AR point observations."""
from evaluate import cv,ARFrame,project,np
from calibrate import names
cv.setNumThreads(1)
def descriptors(im,p):
    y,x=np.mgrid[-10:11:2,-10:11:2]
    z=cv.remap(im,p[:,None].astype('f')+np.c_[x.ravel(),y.ravel()].astype('f'),None,cv.INTER_LINEAR).astype('f')
    h=z-z.mean(1,keepdims=True)
    return z,h/np.maximum(1,np.linalg.norm(h,axis=1,keepdims=True))

def run(name):
    root='../../../'+name
    cap=cv.VideoCapture(root+'.MOV')
    cap.set(cv.CAP_PROP_ORIENTATION_AUTO,0)
    history={}
    rows=[]
    with open(root+'.geo','rb') as file:
        j=-1
        while size:=file.read(4):
            j+=1
            frame=ARFrame.FromString(file.read(int.from_bytes(size,'little')))
            ok,f=cap.read()
            assert ok
            if j%5: continue
            cloud=frame.raw_feature_points
            if len(cloud.point)<2: continue
            H,W=f.shape[:2]
            h=round(640*H/W)
            im=cv.resize(cv.cvtColor(f,cv.COLOR_BGR2GRAY),(640,h),interpolation=cv.INTER_AREA)
            xy=project(frame.camera,np.array([[p.x,p.y,p.z] for p in cloud.point]),640,h)
            valid=((xy>=12)&(xy<[628,h-12])).all(1)
            keys=[k for k,v in zip(cloud.identifier,valid) if v]
            if len(keys)<2: continue
            z,hist=descriptors(im,xy[valid])
            for idx,key in enumerate(keys):
                if key in history:
                    last,raw,norm=history[key]
                    gap=j-last
                    if gap>=10:
                        rows.append([gap,len(keys),np.argmin(((z-raw)**2).sum(1))==idx,
                                     np.argmax(hist@norm)==idx])
                history[key]=(j,z[idx].copy(),hist[idx].copy())
    cap.release()
    return np.asarray(rows).reshape(-1,4)
if __name__=='__main__':
    results=[]
    for n in names:
        r=run(n)
        results.append(r)
        print(n,len(r),r.mean(0) if len(r) else '-',flush=True)
    a=np.vstack(results)
    for lower in [10,30,60]:
        r=a[a[:,0]>=lower]
        print('gap >=',lower,len(r),r.mean(0) if len(r) else '-')
