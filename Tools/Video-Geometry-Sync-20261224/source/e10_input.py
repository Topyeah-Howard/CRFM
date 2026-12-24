"""Public read-only interface. NumPy is the only dependency."""
import json
from pathlib import Path
import numpy as np

def observations(root,owner,frame):
    """Return boolean region, outline and internal structure; None if unobserved."""
    fn=Path(root)/'lines'/f'owner-{int(owner):04d}'/f'obs{int(frame):07d}.npz'
    if not fn.is_file():return None
    with np.load(fn,allow_pickle=False) as a:
        return {name:a[name] for name in ('region','outline','structure')}

def _outline_or_structure(root,owner,frame,name):
    row=observations(root,owner,frame)
    if row is None:return None
    return np.argwhere(row[name])[:,::-1].copy()

def outline_xy(root,owner,frame):
    return _outline_or_structure(root,owner,frame,'outline')

def structure_xy(root,owner,frame):
    return _outline_or_structure(root,owner,frame,'structure')

def load_e10(path):
    with np.load(path,allow_pickle=False) as a:
        if set(a.files)!={'uv','visible'}:raise ValueError('only uv, visible allowed')
        x=a['uv'];m=a['visible']
    if m.ndim!=2 or x.shape!=m.shape+(2,) or not len(m) or m.dtype!=bool or m.sum(1).min()<10 or not np.isfinite(x[m]).all():
        raise ValueError('invalid E10 tracks')
    if (len(m)>1 and ((m[1:]&m[:-1]).sum(1)<1).any()) or not np.isnan(x[~m]).all():raise ValueError('invalid continuity or missing observations')
    return x,m

def compatible(t):
    # Timestamp precision from ffprobe is microseconds. No duplicate, invented or skipped samples.
    return len(t)>1 and bool(np.allclose(np.diff(t),1/60,rtol=0,atol=2e-6))

def iter_e10(root):
    """Yield (owner, frame_indices, uv, visible). Reset network history between yields."""
    root=Path(root)
    data=json.loads((root/'index.json').read_text(encoding='utf8'))
    for key,o in data['owners'].items():
        for clip in o['parts']:
            if not clip['fps60']:continue
            name=Path(clip['file']).name
            with np.load(root/'meta'/name,allow_pickle=False) as meta:
                frame=meta['frame'];t=meta['seconds']
            x,m=load_e10(root/'e10'/name)
            if not compatible(t) or not (np.diff(frame)==1).all() or len(frame)!=len(x) or len(t)!=len(x):
                raise ValueError('Non-continuous input')
            yield int(key),frame,x,m

def iter_model_observations(package):
    """Yield synchronized 2D coordinates and measured links, in the original video pixel grid."""
    with np.load(package,allow_pickle=False) as a:
        spec=json.loads(a['guides'].tobytes())
        if spec.get('alignment')!='same_observation' or spec.get('version')!=2:
            raise ValueError('Expected same-frame observations')
        frame,t,uv,vis,c,r,kind=[a[k] for k in ('frame','seconds','uv','visible','center_px','radius_px','kind')]
        raw=a['structure'];outline=a['outline']
        if len(frame)!=len(spec['frames']):raise ValueError('Frame count differs')
        for k,item in enumerate(spec['frames']):
            if item['frame']!=frame[k] or item['time']!=t[k]:raise ValueError('Timing mismatch')
            shift=np.asarray(item['shift'])
            links=[(i,j,np.asarray(path)-shift) for i,j,path in item['links']]
            yield dict(owner=spec['owner'],segment=spec['segment'],frame=int(frame[k]),seconds=float(t[k]),
                       xy_px=uv[k]*[r,-r]+c[k],uv=uv[k],visible=vis[k],kind=kind,
                       outline_px=np.argwhere(outline[k])[:,::-1]-shift,
                       structure_px=np.argwhere(raw[k])[:,::-1]-shift,links=links)
