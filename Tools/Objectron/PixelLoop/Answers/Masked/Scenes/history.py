"""Use AR IDs for association only. Never read target errors as features."""
from calibrate import names,features,error,np,ExtraTreesRegressor
from evaluate import project,ARFrame,cv

def ids(name,data):
    root='../../../'+name
    cap=cv.VideoCapture(root+'.MOV')
    cap.set(cv.CAP_PROP_ORIENTATION_AUTO,0)
    w,h=[cap.get(i) for i in [cv.CAP_PROP_FRAME_WIDTH,cv.CAP_PROP_FRAME_HEIGHT]]
    cap.release()
    frames=[]
    with open(root+'.geo','rb') as f:
        while size:=f.read(4):
            frames.append(ARFrame.FromString(f.read(int.from_bytes(size,'little'))))
    rows=[]
    j=0
    for i in range(1,len(frames),10):
        old,cur=frames[i-1:i+1]
        known=set(old.raw_feature_points.identifier)
        cloud=cur.raw_feature_points
        pts=[(k,p.x,p.y,p.z) for k,p in zip(cloud.identifier,cloud.point) if k in known]
        if not pts: continue
        xyz=np.array([p[1:] for p in pts])
        a,b=[project(c,xyz,w,h) for c in (cur.camera,old.camera)]
        good=((np.c_[a,b]>=10)&(np.c_[a,b]<[w-10,h-10]*2)).all(1)
        if not good.any(): continue
        assert np.allclose((b-a)[good],data[data[:,0]==j,-2:])
        rows.extend((i,k[0]) for k,g in zip(pts,good) if g)
        j+=1
    assert len(rows)==len(data)
    return rows

def memory(rows,x):
    cache={}
    out=[]
    for (i,k),v in zip(rows,x):
        prev=cache.get(k)
        if prev is None or i-prev[0]>30: count,mean=0,v
        else:
            assert i>prev[0]
            count,mean=prev[1:]
        out.append(np.r_[count,mean,abs(v-mean)])
        cache[k]=i,count+1,mean+(v-mean)/min(count+1,8)
    return np.array(out)

def main():
    data=[np.load(n+'-tracks.npy') for n in names]
    x=list(map(features,data))
    hist=[memory(ids(n,d),v) for n,d,v in zip(names,data,x)]
    pooled=[]
    for i,(name,test) in enumerate(zip(names,data)):
        train=np.vstack(data[:i]+data[i+1:])
        valid=train[:,16]>0
        e=error(train)[valid]
        errors=error(test)
        out=[errors[:,0]]
        for xx in [x,[np.c_[v,h] for v,h in zip(x,hist)]]:
            model=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=80,random_state=51)
            model.fit(np.vstack(xx[:i]+xx[i+1:])[valid],e[:,:1]-e[:,1:])
            gain=model.predict(xx[i])
            chosen=np.argmax(np.c_[np.zeros(len(test)),gain],axis=1)
            out.append(errors[np.arange(len(test)),chosen])
        r=np.column_stack(out)
        print(name,len(r),sum(hist[i][:,0]>0),int(hist[i][:,0].max()),r.mean(0),np.percentile(r,95,axis=0))
        pooled.append(np.c_[hist[i][:,0],r])
    a=np.vstack(pooled)
    for threshold in [0,1,5]:
        r=a[a[:,0]>=threshold,1:]
        print('prior >=',threshold,len(r),r.mean(0),np.percentile(r,95,axis=0))
if __name__=='__main__': main()
