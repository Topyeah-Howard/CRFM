"""Image-only correction field with sparse AR readout."""
from evaluate import ARFrame,project,cv
from calibrate import names,np
from scipy.spatial import cKDTree
from collections import deque
cv.setNumThreads(1)

def normalize(f):
    f=f.astype('f')
    hi=f-cv.GaussianBlur(f,(0,0),2.5)
    return (128+36*hi/np.sqrt(cv.GaussianBlur(hi*hi,(0,0),3)+9)).clip(0,255).astype('u1')

def lk(a,b,p):
    q,s,_=cv.calcOpticalFlowPyrLK(a,b,p,None,maxLevel=2)
    r,v,_=cv.calcOpticalFlowPyrLK(b,a,q,None,maxLevel=2)
    return q,(s.ravel()*v.ravel()>0)&(np.linalg.norm(r-p,axis=1)<.65)

def proposals(images):
    p=cv.goodFeaturesToTrack(images[-1],600,.01,7)[:,0]
    q,g=lk(images[-1],images[-2],p)
    p,q=p[g],q[g]
    routes=[q]
    for lag in (3,6):
        if len(images)<=lag: continue
        past,ok=lk(images[-1],images[-lag-1],p)
        via,ok2=lk(images[-lag-1],images[-2],past)
        use=ok&ok2&(np.linalg.norm(via-q,axis=1)<1.5)
        routes.append(np.where(use[:,None],via,q))
    return p,q-p,np.mean(routes,axis=0)-p

def estimate(p,f,x):
    if len(p)<10: return np.zeros_like(x),np.zeros(len(x),bool)
    d,j=cKDTree(p).query(x,k=10)
    delta=(p[j]-x[:,None])/32
    design=np.concatenate([np.ones((*d.shape,1)),delta],axis=2)
    val=f[j]
    wt=np.exp(-(d/40)**2)
    for _ in range(3):
        lhs=design.transpose(0,2,1)*wt[:,None]
        coeff=np.linalg.solve(lhs@design+np.diag([1e-6,.05,.05]),lhs@val)
        residual=np.linalg.norm(design@coeff-val,axis=2)
        wt=np.exp(-(d/40)**2)/(1+(residual/.5)**2)
    return coeff[:,0],(wt.sum(1)>4)&(d[:,0]<16)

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
        p,f,t=proposals(buf)
        seed=batch[:,3:5]
        out=[seed]
        for flow in (f,t):
            pred,good=estimate(p,flow,a[valid]*scale)
            delta=pred-seed*scale
            use=good&(np.linalg.norm(delta,axis=1)<1.5)
            out.append(seed+.5*delta/scale*use[:,None])
        rows.append(np.stack([np.linalg.norm(z-batch[:,-2:],axis=1) for z in out],1))
    cap.release()
    return np.vstack(rows)

if __name__=='__main__':
    allrows=[]
    for name in names:
        e=clip(name)
        print(name,len(e),sum(e[:,0]!=e[:,1]),e.mean(0),np.percentile(e,95,axis=0),flush=True)
        allrows.append(e)
    e=np.vstack(allrows)
    print('pooled',len(e),sum(e[:,0]!=e[:,1]),e.mean(0),np.percentile(e,95,axis=0))
