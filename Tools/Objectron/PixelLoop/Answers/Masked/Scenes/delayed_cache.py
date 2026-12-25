"""AR provides the original queries and galleries, not future paths."""
from return_space import cv,np,project,ARFrame,descriptors,names,normalize,lk,advance,predict
from return_rank import split

def load(name):
    root='../../../'+name
    cap=cv.VideoCapture(root+'.MOV')
    cap.set(cv.CAP_PROP_ORIENTATION_AUTO,0)
    frames=[]
    galleries=[]
    with open(root+'.geo','rb') as file:
        index=-1
        while size:=file.read(4):
            index+=1
            buf=file.read(int.from_bytes(size,'little'))
            if index%5:
                assert cap.grab()
                continue
            ok,im=cap.read()
            assert ok
            H,W=im.shape[:2]
            h=round(640*H/W)
            frames.append(cv.resize(cv.cvtColor(im,cv.COLOR_BGR2GRAY),(640,h),interpolation=cv.INTER_AREA))
            frame=ARFrame.FromString(buf)
            cloud=frame.raw_feature_points
            if len(cloud.point)<2:
                galleries.append(([],None))
                continue
            xy=project(frame.camera,np.array([[p.x,p.y,p.z] for p in cloud.point]),640,h)
            valid=((xy>=12)&(xy<[628,h-12])).all(1)
            keys=[k for k,v in zip(cloud.identifier,valid) if v]
            galleries.append((keys,xy[valid]))
    cap.release()
    return frames,galleries

def run(name):
    frames,galleries=load(name)
    previous={}
    base=split(np.load(name+'-return.npy'))
    cache=[]
    images=list(map(normalize,frames))
    for i,(keys,xy) in enumerate(galleries):
        if len(keys)<2: continue
        events={}
        for idx,k in enumerate(keys):
            if k in previous:
                t,pos=previous[k]
                if i-t>=2: events.setdefault(t,[]).append((idx,pos))
            previous[k]=i,xy[idx]
        if not events: continue
        offset=len(cache)
        indices=sorted(idx for group in events.values() for idx,_ in group)
        cache.extend(np.full((len(keys),7,6),np.nan) for _ in indices)
        p=xy.astype('f')
        valid=np.ones(len(keys),bool)
        for j in range(i,min(i+7,len(frames))):
            if j>i:
                p,ok=lk(images[j-1],images[j],p)
                valid &= ok & (p>=11).all(1)&(p<[629,frames[j].shape[0]-11]).all(1)
            z,hist=descriptors(frames[j],p)
            for t,group in events.items():
                # Reverse image-only path to the query frame.
                back,good=lk(images[j],images[t],p)
                # Independent robust camera motion for a fallback.
                H,_,_=advance(frames[t],frames[j])
                for idx,pos in group:
                    row=offset+indices.index(idx)
                    assert base[row][idx,2]==1 and base[row][0,1]==5*(i-t)
                    raw,norm=descriptors(frames[t],pos[None])
                    err=np.sqrt(((z-raw)**2).mean(1))
                    if j==i: assert np.allclose(err,base[row][:,3],atol=.001)
                    est=cv.perspectiveTransform(pos[None,None],H)[0,0]
                    f=np.c_[err,1-hist@norm[0],np.linalg.norm(p-est,axis=1),
                            np.linalg.norm(back-pos,axis=1),good,valid]
                    cache[row][:,j-i]=f
    assert len(cache)==len(base)
    np.save(name+'-delay',np.vstack(cache).astype('f'))
    print(name,len(cache),flush=True)
if __name__=='__main__':
    for n in names: run(n)
