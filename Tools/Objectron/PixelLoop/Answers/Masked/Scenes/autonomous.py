"""Independent image tracks. Query coordinates are used only in readout."""
from calibrate import names,np
from evaluate import cv
from scipy.spatial import cKDTree
cv.setNumThreads(1)

def patches(im,p):
    y,x=np.mgrid[-3:4,-3:4]
    a=cv.remap(im,p[:,None]+np.c_[x.ravel(),y.ravel()].astype('f'),None,cv.INTER_LINEAR).astype('f')
    mean=a.mean(1)
    return (a-mean[:,None])/(a.std(1)[:,None]+2),mean

def frames(root,lk=cv.calcOpticalFlowPyrLK):
    cap=cv.VideoCapture(root+'.MOV')
    cap.set(cv.CAP_PROP_ORIENTATION_AUTO,0)
    p=np.empty((0,2),'f')
    size=None
    i=0
    while True:
        ok,f=cap.read()
        if not ok: break
        H,W=f.shape[:2]
        size=(640,round(H*640/W))
        im=cv.resize(cv.cvtColor(f,cv.COLOR_BGR2GRAY),size,interpolation=cv.INTER_AREA)
        if len(p):
            q,s,_=lk(prev,im,p,None,maxLevel=3)
            back,r,_=lk(im,prev,q,None,maxLevel=3)
            fb=np.linalg.norm(back-p,axis=1)
            good=((q>=5)&(q<np.array(size)-5)).all(1)&(fb<1)&(s.ravel()*r.ravel()>0)
            p=q[good]
            template,light,age=[a[good] for a in (template,light,age)]
            if len(p):
                t,l=patches(im,p)
                diff=abs(template-t).mean(1)
                keep=diff<.85
                age+=1
                if i%10==1:
                    yield i,p[keep],np.c_[age,diff,fb[good],abs(l-light),l-light][keep],np.array(size)/[W,H]
                template+=.04*(t-template)
                light+=.35*(l-light)
                p,template,light,age=[a[keep] for a in (p,template,light,age)]
            elif i%10==1: yield i,p,np.empty((0,5)),np.array(size)/[W,H]
        elif i%10==1: yield i,p,np.empty((0,5)),np.array(size)/[W,H]
        if len(p)<500:
            mask=np.full(im.shape,255,'u1')
            for x,y in np.rint(p).astype(int): cv.circle(mask,(x,y),7,0,-1)
            new=cv.goodFeaturesToTrack(im,700-len(p),.008,8,mask=mask)
            if new is not None:
                new=new[:,0]
                a,b=patches(im,new)
                if len(p):
                    template=np.vstack([template,a])
                    light=np.r_[light,b]
                    age=np.r_[age,np.zeros(len(new))]
                else: template,light,age=a,b,np.zeros(len(new))
                p=np.vstack([p,new])
        prev=im
        i+=1
    cap.release()

def extract(suffix,lk=cv.calcOpticalFlowPyrLK):
    from history import ids
    from evaluate import ARFrame,project
    for name in names:
        root='../../../'+name
        data=np.load(name+'-tracks.npy')
        times=set(i for i,k in ids(name,data))
        geo=[]
        with open(root+'.geo','rb') as file:
            while size:=file.read(4):
                geo.append(ARFrame.FromString(file.read(int.from_bytes(size,'little'))))
        rows=[]
        for i,p,h,scale in frames(root,lk):
            if i not in times: continue
            old,now=geo[i-1:i+1]
            known=set(old.raw_feature_points.identifier)
            cloud=now.raw_feature_points
            xyz=np.array([[v.x,v.y,v.z] for k,v in zip(cloud.identifier,cloud.point) if k in known])
            W,H=640/scale[0],round(now.camera.image_resolution_height*640/now.camera.image_resolution_width)/scale[1]
            a,b=[project(c,xyz,W,H) for c in (now.camera,old.camera)]
            valid=((np.c_[a,b]>=10)&(np.c_[a,b]<[W-10,H-10]*2)).all(1)
            assert np.allclose((b-a)[valid],data[data[:,0]==len(rows),-2:])
            d,j=cKDTree(p).query(a[valid]*scale,distance_upper_bound=8)
            rows.append(np.vstack([h,np.zeros(5)])[j])
        out=np.vstack(rows)
        assert len(out)==len(data)
        np.save(name+suffix,out)
        print(name,len(out),sum(out[:,0]>0),sum(out[:,0]>=30),out[:,0].max(),flush=True)
if __name__=='__main__': extract('-visual')
