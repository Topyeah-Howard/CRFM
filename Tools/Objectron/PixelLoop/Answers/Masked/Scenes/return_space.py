"""Re-identification events using AR queries and image-only motion."""
from return_real import cv,np,project,ARFrame,descriptors,names
from group_flow import normalize,lk,estimate

def advance(prev,now):
    a,b=normalize(prev),normalize(now)
    p=cv.goodFeaturesToTrack(a,650,.01,7)[:,0]
    q,ok=lk(a,b,p)
    p,q=p[ok],q[ok]
    H=None
    if len(p)>=12:
        H,_=cv.findHomography(p,q,cv.RANSAC,2.)
    if H is None: H=np.eye(3)
    return H,p,q-p

def predict(pos,steps):
    g=pos.copy()
    loc=pos.copy()
    for H,p,d in steps:
        g=cv.perspectiveTransform(g[None],H)[0]
        base=cv.perspectiveTransform(loc[None],H)[0]
        flow,ok=estimate(p,d,loc)
        local=loc+flow
        use=ok&(np.linalg.norm(local-base,axis=1)<20)
        loc=np.where(use[:,None],local,base)
    return g,loc

def features(pos,steps,old,new,xy,z,hist,raw,norm):
    global_xy,local=predict(pos[None],steps)
    def dist(center): return np.linalg.norm(xy-center,axis=1)
    # Context rings and local contrast, measured at query and every candidate.
    desc=[]
    for radius in [6,18,34]:
        ang=np.arange(16)*np.pi/8
        offset=np.c_[np.cos(ang),np.sin(ang)].astype('f')*radius
        def ring(im,pt):
            return cv.remap(im,pt.astype('f')[:,None]+offset,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT).astype('f')
        r,s=ring(old,pos[None]),ring(new,xy)
        desc.extend([abs(s-r).mean(1),abs((s-s.mean(1,keepdims=True))-(r-r.mean())).mean(1)])
    return np.column_stack([np.sqrt(((z-raw)**2).mean(1)),1-hist@norm,dist(pos),dist(global_xy),dist(local),*desc])

def run(name):
    root='../../../'+name
    cap=cv.VideoCapture(root+'.MOV')
    cap.set(cv.CAP_PROP_ORIENTATION_AUTO,0)
    history={}
    rows=[]
    frames=[]
    motion=[]
    with open(root+'.geo','rb') as file:
        j=-1
        while size:=file.read(4):
            j+=1
            frame=ARFrame.FromString(file.read(int.from_bytes(size,'little')))
            if j%5:
                assert cap.grab()
                continue
            ok,f=cap.read()
            assert ok
            H,W=f.shape[:2]
            h=round(640*H/W)
            im=cv.resize(cv.cvtColor(f,cv.COLOR_BGR2GRAY),(640,h),interpolation=cv.INTER_AREA)
            if frames: motion.append(advance(frames[-1],im))
            frames.append(im)
            cloud=frame.raw_feature_points
            if len(cloud.point)<2: continue
            xy=project(frame.camera,np.array([[p.x,p.y,p.z] for p in cloud.point]),640,h)
            valid=((xy>=12)&(xy<[628,h-12])).all(1)
            keys=[k for k,v in zip(cloud.identifier,valid) if v]
            if len(keys)<2: continue
            xy=xy[valid]
            z,hist=descriptors(im,xy)
            for idx,key in enumerate(keys):
                if key in history:
                    last,pos,raw,norm=history[key]
                    gap=j-last
                    if gap>=10:
                        a=features(pos,motion[last//5:],frames[last//5],im,xy,z,hist,raw,norm)
                        rows.append(np.c_[np.full(len(a),len(rows)),np.full(len(a),gap),np.arange(len(a))==idx,a])
                history[key]=(j,xy[idx],z[idx],hist[idx])
    cap.release()
    data=np.vstack(rows)
    np.save(name+'-return',data)
    print(name,len(rows),len(data),flush=True)
if __name__=='__main__':
    for name in names: run(name)
