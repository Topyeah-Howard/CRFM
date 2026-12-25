from surface_cues import measure
from evaluate import ARFrame,project,cv
from calibrate import names,np
from scipy.spatial import cKDTree
from collections import deque
cv.setNumThreads(1)

def normalize(f):
    f=f.astype('f')
    hi=f-cv.GaussianBlur(f,(0,0),2.5)
    return (128+36*hi/np.sqrt(cv.GaussianBlur(hi*hi,(0,0),3)+9)).clip(0,255).astype('u1')

def clip(name):
    root='../../../'+name
    data=np.load(name+'-tracks.npy')
    geo=[]
    with open(root+'.geo','rb') as file:
        while size:=file.read(4):
            geo.append(ARFrame.FromString(file.read(int.from_bytes(size,'little'))))
    cap=cv.VideoCapture(root+'.MOV')
    cap.set(cv.CAP_PROP_ORIENTATION_AUTO,0)
    buf=deque(maxlen=7)
    rows=[]
    for i,cur in enumerate(geo):
        ok,im=cap.read()
        assert ok
        H,W=im.shape[:2]
        size=(640,round(H*640/W))
        scale=np.array(size)/[W,H]
        buf.append(normalize(cv.resize(cv.cvtColor(im,cv.COLOR_BGR2GRAY),size,interpolation=cv.INTER_AREA)))
        if i%10!=1: continue
        old=geo[i-1]
        ids=set(old.raw_feature_points.identifier)
        cloud=cur.raw_feature_points
        xyz=np.array([[p.x,p.y,p.z] for k,p in zip(cloud.identifier,cloud.point) if k in ids])
        if not len(xyz): continue
        a,b=[project(c,xyz,W,H) for c in (cur.camera,old.camera)]
        valid=((np.c_[a,b]>=10)&(np.c_[a,b]<[W-10,H-10]*2)).all(1)
        if not valid.any(): continue
        batch=data[data[:,0]==len(rows)]
        assert np.allclose((b-a)[valid],batch[:,-2:])
        color=cv.resize(im,size,interpolation=cv.INTER_AREA)
        rows.append(measure(buf[-1],buf[-2],color,a[valid]*scale))
    cap.release()
    np.savez(name+'-cues.npz',*map(np.concatenate,zip(*rows)),scale=scale)
    print(name,len(rows),flush=True)
if __name__=='__main__':
    for name in names: clip(name)
