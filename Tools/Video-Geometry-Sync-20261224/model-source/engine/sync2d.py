"""Common validator for the two-dimensional and optional 3D consumers."""
import csv,json,hashlib
from pathlib import Path
import numpy as np

def require(ok,reason):
    if not ok:raise ValueError(reason)

def validate(path,xyz=None):
    with np.load(path,allow_pickle=False) as a:
        names={'masks','radius','guides','structure','outline','frame','seconds','uv','visible','kind','center_px','radius_px'}
        require(set(a.files)==names and len(a.files)==len(names),'Expected a same-frame synchronized observation NPZ package')
        d={k:a[k] for k in names}
    doc=json.loads(d['guides'].tobytes())
    require(doc['version']==2 and doc['alignment']=='same_observation','Only same_observation v2 packages are accepted')
    x,m=d['uv'],d['visible']
    T,N=m.shape;mask=d['masks'];S=mask.shape[-1];half=(S-1)/2
    require(mask.shape==(T,S,S) and S%2==1 and T and doc['slots']==N and len(doc['frames'])==T,'Frame count or tracked slot count mismatch')
    require(d['frame'].shape==d['seconds'].shape==(T,) and np.all(np.diff(d['frame'])==1) and np.all(np.diff(d['seconds'])>0),'Frame indices or timestamps are not strictly contiguous/monotonic')
    require(m.dtype==bool and x.shape==(T,N,2) and np.isfinite(x[m]).all() and np.isnan(x[~m]).all() and d['kind'].shape==(N,) and d['center_px'].shape==(T,2),'Malformed 2D coordinates, visibility mask, or slot metadata')
    r=float(d['radius_px'])
    require(np.isfinite(r) and r>0 and np.isclose(r*float(d['radius']),half),'Coordinate normalization radius mismatch')
    for k in ['outline','structure','masks']:
        require(d[k].shape==mask.shape and d[k].dtype==bool,'Malformed boolean layer mask')
    if xyz is not None:
        require(xyz.shape==m.shape+(3,) and np.array_equal(np.isfinite(xyz).all(2),m),'3D XYZ shape or finite-visibility mask disagrees with 2D observation')
        require(np.allclose(xyz[:,:,:2][m],x[m],rtol=0,atol=1e-5),'XYZ XY coordinates do not match same-frame normalized 2D observations (do not pass unaligned next-frame predictions)')
    rows=[]
    for k,item in enumerate(doc['frames']):
        require(item['frame']==int(d['frame'][k]) and item['time']==float(d['seconds'][k]),'Coordinate and construction-line timestamps disagree')
        center=d['center_px'][k];shift=np.asarray(item['shift']);offset=np.asarray(item['offset'])
        require(shift.shape==(2,) and shift.dtype.kind=='i' and np.allclose(shift+center+offset,half,rtol=0,atol=1e-7),'Square-canvas shift/center/offset transform mismatch')
        outline=d['outline'][k];line=d['structure'][k]
        require(not (line&outline).any() and not ((line|outline)&~mask[k]).any(),'Foreground mask, contour, and interior construction-line layers overlap illegally')
        ids=np.flatnonzero(m[k]);pos=x[k,ids]*[r,-r]+center+shift
        points=np.rint(pos).astype(int)
        require((points>=0).all() and (points<S).all(),'Projected pixel coordinates fall outside canvas bounds')
        xy=dict(zip(ids,map(tuple,points)))
        for j,(u,v) in xy.items():
            typ=d['kind'][j]
            require(typ in (1,2) and (outline if typ==1 else line)[v,u],'Tracked point kind disagrees with contour/interior line pixel mask')
        seen=set()
        for i,j,p in item['links']:
            require(i in xy and j in xy and i<j and (i,j) not in seen,'Invalid or duplicate construction-line endpoint pair')
            seen.add((i,j))
            require(len(p)>=2 and tuple(p[0])==xy[i] and tuple(p[-1])==xy[j],'Polyline pixel endpoints disagree with tracked frame vertex positions')
            last=None
            for u,v in p:
                require(0<=u<S and 0<=v<S and line[v,u],'Construction-line pixel lies outside current-frame interior line mask')
                if last is not None:require(max(abs(u-last[0]),abs(v-last[1]))==1,'Construction-line path cannot jump across disconnected pixel gaps')
                last=u,v
        rows.append([item['frame'],item['time'],len(ids),int(line.sum()),len(seen)])
    return doc,rows

def inspect(src,dst):
    doc,rows=validate(src)
    out=Path(dst);out.mkdir(parents=True,exist_ok=False)
    (out/'observed-links.json').write_text(json.dumps(doc,separators=(',',':')),encoding='utf8')
    with (out/'frames.csv').open('w',newline='') as fp:
        w=csv.writer(fp);w.writerow(['source_frame','seconds','visible_xy','structure_pixels','linked_paths']);w.writerows(rows)
    print('Validated 2D frames',len(rows),'links',sum(i[-1] for i in rows))
