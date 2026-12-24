"""Convert measured 2-D line tracks into the exact predict(uv,visible) input.
No network inference, camera pose, 3-D geometry or depth is used here.
"""
import json,sys
from pathlib import Path
import cv2 as cv
from motion2d import support
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0,str(Path(__file__).resolve().parent/"observe"))
from sequence import frames
cv.setNumThreads(1)

from e10_input import load_e10,compatible

def transport(a,b,tracks,edges,region):
    if not tracks:return []
    p=np.float32([z[1] for z in tracks]).reshape(-1,1,2)
    args=dict(winSize=(17,17),maxLevel=3,criteria=(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_COUNT,30,.01))
    q,m,_=cv.calcOpticalFlowPyrLK(a,b,p,None,**args)
    back,n,_=cv.calcOpticalFlowPyrLK(b,a,q,None,**args)
    fb=np.linalg.norm((p-back)[:,0],axis=1)
    ok=(m[:,0]>0)&(n[:,0]>0)&np.isfinite(q).all((1,2))&(fb<=1.25)
    A=support(a,b,region)
    if A is not None:
        shared=cv.transform(p,A)
        delta=np.linalg.norm((q-shared)[:,0],axis=1)
        ok &= (delta<=1.5)
        q=shared
    best={}
    for kind in (1,2):
        idx=[j for j,v in enumerate(tracks) if ok[j] and v[2]==kind]
        candidates=np.argwhere(edges[kind])[:,::-1]
        if not len(candidates) or not idx:continue
        distance,near=cKDTree(candidates).query(q[idx,0],distance_upper_bound=2.25)
        for j,d,k in zip(idx,distance,near):
            if not np.isfinite(d):continue
            xy=tuple(map(int,candidates[k]));score=d+fb[j]
            if xy not in best or best[xy][0]>score:
                best[xy]=(score,(tracks[j][0],q[j,0].copy(),kind,xy))
    return sorted([x[1] for x in best.values()],key=lambda a:a[0])

def seed(gray,edges,tracks,start,limit):
    """Shared cap across both line types. New observations always get fresh slots."""
    target=min(limit,192)
    if len(tracks)>=target or start>=limit:return start
    quality=cv.cornerMinEigenVal(gray,5)
    free=np.ones_like(gray)
    distance=max(2,int(np.sqrt(edges[0].sum()/target)*.38))
    for _,_,_,xy in tracks:cv.circle(free,xy,distance,0,-1)
    seq=[]
    for k in [1,2]:
        y,x=np.nonzero(edges[k]);order=np.argsort(-quality[y,x],kind='stable')
        seq.append(iter(zip(x[order].tolist(),y[order].tolist())))
    live=[True,True]
    while any(live) and len(tracks)<target and start<limit:
        for j,it in enumerate(seq):
            if not live[j] or len(tracks)>=target or start>=limit:continue
            for x,y in it:
                if free[y,x] and quality[y,x]>0:
                    tracks.append((start,np.float32([x,y]),j+1,(x,y)))
                    start+=1;cv.circle(free,(x,y),distance,0,-1);break
            else:live[j]=False
    return start

class Subject:
    def __init__(self,key,root,limit):
        self.key=key;self.root=root;self.limit=limit;self.clips=[];self.issues=[];self.reset()
    def reset(self):
        self.rows=[];self.active=[];self.next=0;self.center=None;self.radius=None
    def finish(self):
        if self.rows:
            r=self.rows;times=np.array([item[1] for item in r])
            n=self.next
            # N is the same configured capacity for every owner / segment.
            v=np.full((len(r),self.limit,2),np.nan,'f')
            kind=np.zeros(self.limit,'u1')
            for i,(_,_,center,points) in enumerate(r):
                for j,xy,k in points:
                    if kind[j] and kind[j]!=k:raise RuntimeError('slot reused')
                    kind[j]=k
                    v[i,j]=(np.asarray(xy)-center)*[1,-1]/self.radius
            m=np.isfinite(v).all(-1)
            stem=f'owner-{int(self.key):04d}-part-{len(self.clips)+1:04d}'
            valid=compatible(times)
            path=self.root/('e10' if valid else 'native')/(stem+'.npz')
            path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path,uv=v,visible=m)
            load_e10(path)
            np.savez_compressed(self.root/'meta'/(stem+'.npz'),frame=[a[0] for a in r],seconds=times,
                center_px=np.array([a[2] for a in r]),radius_px=self.radius,kind=kind)
            self.clips.append(dict(file=str(path.relative_to(self.root)),first=r[0][0],last=r[-1][0],frames=len(r),fps60=valid,
                slots=self.limit,assigned=n,min_visible=int(m.sum(1).min()),max_visible=int(m.sum(1).max()),outline_samples=int(m[:,kind==1].sum()),line_samples=int(m[:,kind==2].sum())))
        self.reset()
    def gap(self,i,reason):
        self.finish();self.issues.append([i,reason])
    def step(self,i,t,prev,gray,edges,state):
        if state=='missing' or edges is None:return self.gap(i,'missing')
        kept=transport(prev,gray,self.active,edges,self.lastmask) if self.active else []
        if self.rows and (not kept or (self.next>=self.limit and len(kept)<10)):
            self.finish();kept=[]
        if state=='full':
            y,x=np.nonzero(edges[0])
            if len(x)<10:return self.gap(i,'area')
            center=np.array([x.mean(),y.mean()])
            if self.radius is None:self.radius=float(np.hypot(x-center[0],y-center[1]).max())
        else:
            if self.center is None or len(kept)<10:return self.gap(i,'partial_no_anchor')
            old={v[0]:v[1] for v in self.active}
            center=self.center+np.median([p-old[j] for j,p,_,_ in kept],axis=0)
        self.next=seed(gray,edges,kept,self.next,self.limit)
        if len(kept)<10:return self.gap(i,'less_than_10')
        points=[(j,xy,k) for j,_,k,xy in kept]
        pixels=np.array([v[1] for v in points])
        if np.linalg.matrix_rank(pixels-pixels[0])<2:return self.gap(i,'collinear')
        self.active=kept;self.center=center;self.lastmask=edges[0]
        self.rows.append((i,float(t),center,points))

def convert(src,observations,out,limit=576):
    if not 10<=limit<=100000:raise ValueError('invalid global point cap')
    root=Path(observations);out=Path(out);out.mkdir(parents=True,exist_ok=False)
    (out/'meta').mkdir();(out/'lines').mkdir()
    data=json.loads((root/'timeline.json').read_text());data['source']=str(src)
    owners={};prev=None
    for i,t,f in frames(data):
        gray=cv.cvtColor(f,cv.COLOR_BGR2GRAY);info=data['rows'][i]
        if i!=info['frame']:raise ValueError('timeline mismatch')
        for key,o in info['owners'].items():
            if key not in owners:owners[key]=Subject(key,out,limit)
            folder=f'owner-{int(key):04d}';file=root/folder/f'obs{i:07d}.npz'
            edges=None
            if file.is_file():
                with np.load(file,allow_pickle=False) as a:
                    if int(a['frame'])!=i or int(a['owner'])!=int(key):raise ValueError('wrong ID')
                    edges=a['o'][:3]>0
                if (edges[1]&edges[2]).any() or ((edges[1]|edges[2])&~edges[0]).any():raise ValueError('line mask mismatch')
                target=out/'lines'/folder;target.mkdir(exist_ok=True)
                np.savez_compressed(target/file.name,region=edges[0],outline=edges[1],structure=edges[2])
            owners[key].step(i,t,prev,gray,edges,o['source'])
        for key,subject in owners.items():
            if key not in info['owners'] and subject.rows:subject.gap(i,'absent')
        prev=gray
    for obj in owners.values():obj.finish()
    report=dict(frames=len(data['rows']),width=data['width'],height=data['height'],cap=limit,seconds=[float(t) for t in data['timestamps']],
        owners={k:dict(parts=o.clips,gaps=o.issues) for k,o in owners.items()})
    (out/'index.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('frames',report['frames'],'owners',len(owners),'E10 parts',len(list((out/'e10').glob('*.npz'))),flush=True)
    return report
