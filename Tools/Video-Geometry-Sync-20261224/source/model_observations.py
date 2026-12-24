"""2-D-only output for Geometry. No E10 weights / predicted coordinates used."""
from pathlib import Path
import numpy as np, json, hashlib,sys, tempfile
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from e10_input import observations,load_e10,compatible

def trace(mask,pixel,ids):
    """Voronoi neighbours on the 8-connected observed line graph, never across background."""
    if len(ids)<2:return []
    y,x=np.nonzero(mask);n=len(x)
    pos=np.full(mask.shape,-1,'i');pos[y,x]=np.arange(n)
    seeds=pos[pixel[:,1],pixel[:,0]]
    if (seeds<0).any() or len(set(seeds))!=len(ids):raise ValueError('incorrect anchor')
    u=[];v=[];w=[]
    for dy,dx in [(1,0),(0,1),(1,1),(1,-1)]:
        a=pos[:len(mask)-dy,max(0,-dx):mask.shape[1]-max(0,dx)]
        b=pos[dy:,max(0,dx):mask.shape[1]-max(0,-dx)]
        good=(a>=0)&(b>=0)
        u.append(a[good]);v.append(b[good]);w.append(np.full(good.sum(),np.hypot(dy,dx)))
    u,v,w=map(np.concatenate,(u,v,w))
    g=csr_matrix((w,(u,v)),shape=(n,n))
    d,prev,origin=dijkstra(g,directed=False,indices=seeds,min_only=True,return_predecessors=True)
    cross=(origin[u]!=origin[v])&(origin[u]>=0)&(origin[v]>=0)
    lab=dict(zip(map(int,seeds),map(int,ids)))
    def walk(j):
        path=[]
        while j>=0:
            path.append([int(x[j]),int(y[j])]);j=prev[j]
        return path
    best={}
    for a,b,c in zip(u[cross],v[cross],w[cross]):
        i,j=lab[origin[a]],lab[origin[b]]
        if i>j:i,j,a,b=j,i,b,a
        dist=d[a]+c+d[b]
        if (i,j) not in best or dist<best[i,j][0]:best[i,j]=dist,a,b
    out=[]
    for (i,j),(dist,a,b) in sorted(best.items()):
        p=walk(a)[::-1]+walk(b)
        if dist<=np.pi/2*np.linalg.norm(np.subtract(p[0],p[-1]))+1:
            out.append([i,j,p])
    return out

def generate(root,out):
    root=Path(root)
    info=json.loads((root/'index.json').read_text())
    for owner,o in info['owners'].items():
        for clip in o['parts']:
            name=Path(clip['file']).name;track=root/('e10' if clip['fps60'] else 'native')/name
            uv,m=load_e10(track)
            with np.load(root/'meta'/name,allow_pickle=False) as z:
                frames,t,centers,r,kind=[z[k] for k in ['frame','seconds','center_px','radius_px','kind']]
            if compatible(t)!=clip["fps60"] or not (np.diff(frames)==1).all() or len(frames)!=len(m) or len(t)!=len(m):raise ValueError('time mismatch')
            # Move by whole pixels only; retain subpixel offsets for the curve fitter.
            # Tight square around all actual regions without clipping or resampling.
            half=1
            for k,fr in enumerate(frames):
                z=observations(root,owner,fr);y,x=np.nonzero(z['region'])
                half=max(half,int(np.ceil(np.max(np.abs(np.stack((x,y),1)-centers[k]))))+1)
            S=2*half+1
            if S*S*(len(frames))>530000000:raise ValueError('Observation exceeds model array limit; split into shorter segments')
            masks=np.zeros((len(frames),S,S),bool);structure=np.zeros_like(masks);outline=np.zeros_like(masks)
            rows=[]
            for k,fr in enumerate(frames):
                z=observations(root,owner,fr)
                shift=half-np.rint(centers[k]).astype(int)
                for target,key in [(masks,'region'),(structure,'structure'),(outline,'outline')]:
                    y,x=np.nonzero(z[key]);target[k,y+shift[1],x+shift[0]]=True
                ids=np.flatnonzero(m[k]&(kind==2))
                pixel=np.rint(uv[k,ids]*[r,-r]+centers[k]).astype(int)+shift
                paths=trace(structure[k],pixel,ids)
                rows.append(dict(frame=int(fr),time=float(t[k]),shift=shift.tolist(),offset=(half-shift-centers[k]).tolist(),links=paths))
            spec=dict(version=2,alignment="same_observation",owner=int(owner),segment=Path(name).stem,tracks_sha256=hashlib.sha256(track.read_bytes()).hexdigest(),slots=m.shape[1],frames=rows)
            payload=np.frombuffer(json.dumps(spec,separators=(',',':')).encode(),dtype='u1')
            np.savez_compressed(out/name,masks=masks,radius=np.float64(half/float(r)),outline=outline,structure=structure,guides=payload,visible=m,uv=uv,kind=kind,frame=frames,seconds=t,center_px=centers,radius_px=r)
            print('2D observations',name,len(rows),'links',sum(len(row['links']) for row in rows),flush=True)
def export(root):
    root=Path(root);target=root/'model'
    if target.exists():raise FileExistsError(target)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        out=Path(tmp)/'model';out.mkdir()
        generate(root,out);out.rename(target)
if __name__=='__main__':export(sys.argv[1])
