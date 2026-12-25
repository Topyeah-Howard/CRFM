"""Current-frame assignment. No future observations or ID features."""
from delayed_rank import views,weight,names,np
from evaluate import ARFrame,project,cv
from scipy.optimize import linear_sum_assignment

def groups(name,test):
    root='../../../'+name
    cap=cv.VideoCapture(root+'.MOV')
    cap.set(cv.CAP_PROP_ORIENTATION_AUTO,0)
    h=round(640*cap.get(cv.CAP_PROP_FRAME_HEIGHT)/cap.get(cv.CAP_PROP_FRAME_WIDTH))
    cap.release()
    last={}
    offset=0
    with open(root+'.geo','rb') as f:
        j=-1
        while size:=f.read(4):
            j+=1
            buf=f.read(int.from_bytes(size,'little'))
            if j%5: continue
            frame=ARFrame.FromString(buf)
            cloud=frame.raw_feature_points
            if len(cloud.point)<2: continue
            xy=project(frame.camera,np.array([[p.x,p.y,p.z] for p in cloud.point]),640,h)
            keep=((xy>=12)&(xy<[628,h-12])).all(1)
            keys=[k for k,v in zip(cloud.identifier,keep) if v]
            if len(keys)<2: continue
            xy=xy[keep]
            queries=[]
            for k,key in enumerate(keys):
                if key in last and j-last[key][0]>=10:
                    a,features,_=test[offset]
                    assert a[k,2] and a[0,1]==j-last[key][0]
                    assert np.allclose(np.linalg.norm(xy-last[key][1],axis=1),a[:,5])
                    queries.append((features[0],a[:,6:8],k,a[0,1]))
                    offset+=1
                last[key]=j,xy[k]
            if queries: yield xy,queries
    assert offset==len(test)

def centers(xy,dist):
    # Recover cached forward predictions from their distances to gallery points.
    X=xy-xy.mean(0)
    Y=(X**2).sum(1)[None,:]-dist**2
    C=np.linalg.lstsq(2*X,(Y-Y.mean(1,keepdims=True)).T,rcond=None)[0].T+xy.mean(0)
    assert np.max(abs(np.linalg.norm(C[:,None]-xy,axis=2)-dist))<.001
    return C

def assign(cost):
    return linear_sum_assignment(cost)[1]

def joint(xy,cost,dist):
    top=cost.argmin(1)
    unique=assign(cost)
    if len(cost)<2 or np.linalg.matrix_rank(xy-xy.mean(0))<2:
        return [top,unique,unique,unique,unique]
    pred=.5*(centers(xy,dist[:,:,0])+centers(xy,dist[:,:,1]))
    margin=np.diff(np.sort(cost,axis=1)[:,:2],axis=1).ravel()
    confidence=np.minimum(1,margin/2)*(top==unique)
    radial=np.zeros_like(cost)
    angular=np.zeros_like(cost)
    motion=np.zeros_like(cost)
    for i,center in enumerate(pred):
        v=center-pred
        d=np.linalg.norm(v,axis=1)
        near=np.where((d>2)&(d<180)&(confidence>0))[0]
        if not len(near): continue
        near=near[d[near].argsort()[:6]]
        w=confidence[near]*np.exp(-d[near]/100)
        w/=max(1,w.sum())
        delta=xy[:,None]-xy[unique[near]]
        length=np.linalg.norm(delta,axis=2)
        tol=3+.06*d[near]
        radial[i]=np.minimum(3,abs(length-d[near])/tol)@w
        direction=v[near]/d[near,None]
        # Chord distance includes order reversals.
        angle=np.linalg.norm(delta/np.maximum(.001,length[:,:,None])-direction,axis=2)
        angular[i]=np.minimum(3,angle*d[near]/tol)@w
        motion[i]=np.minimum(3,np.linalg.norm(delta-v[near],axis=2)/tol)@w
    return [top,unique,assign(cost+radial),assign(cost+.5*(radial+angular)),assign(cost+motion)]

def main():
    clips=[views(n) for n in names]
    rng=np.random.default_rng(43)
    pooled=[]
    for i,n in enumerate(names):
        w=weight(sum(clips[:i]+clips[i+1:],[]),0)
        rows=[]
        collisions=0
        count=0
        for xy,queries in groups(n,clips[i]):
            count+=1
            ids=rng.permutation(len(xy))
            order=rng.permutation(len(queries))
            x,d,y,gap=map(np.array,zip(*(queries[k] for k in order)))
            cost=x[:,ids]@w
            choices=joint(xy[ids],cost,d[:,ids])
            collisions+=len(y)-len(set(choices[0]))
            rows.append(np.c_[gap,np.full(len(y),len(y)),ids[np.stack(choices,axis=1)]==y[:,None]])
        a=np.vstack(rows)
        pooled.append(a)
        print(n,'frames',count,'excess picks',collisions,'hits',a[:,2:].sum(0))
    a=np.vstack(pooled)
    assert len(a)==555 and a[:,2].sum()==307
    for label,mask in [('all',a[:,1]>0),('joint',a[:,1]>=2),('long',a[:,0]>=30)]:
        b=a[mask,2:]
        print(label,len(b),b.sum(0),b.mean(0).round(4),'rescued',b[b[:,0]==0].sum(0),'lost',(1-b[b[:,0]==1]).sum(0))
if __name__=='__main__': main()
