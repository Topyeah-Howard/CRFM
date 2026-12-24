"""Check measurement provenance and invariants without loading any neural network."""
import sys
from e10_input import *
def audit(root):
    root=Path(root)
    data=json.loads((root/'index.json').read_text())
    counters={'video_frames':data['frames'],'owners':len(data['owners']),'eligible_frames_by_owner':0,'native_frames_by_owner':0,'outline_points':0,'structure_points':0,'longest_track':0}
    assert data['frames']==len(data['seconds']) and (np.diff(data['seconds'])>0).all()
    for key,owner in data['owners'].items():
        used=set()
        for clip in owner['parts']:
            path=root/clip['file']
            with np.load(root/'meta'/path.name,allow_pickle=False) as meta:
                kind,centers,r,frame,t=[meta[k] for k in ('kind','center_px','radius_px','frame','seconds')]
            uv,m=load_e10(path)
            assert len(frame)==len(m)==len(t) and (np.diff(frame)==1).all()
            assert np.array_equal(np.array(data['seconds'])[frame],t)
            assert not used.intersection(frame);used.update(frame)
            assert (path.parent.name=='e10')==compatible(t)==clip['fps60']
            assert uv.shape==(len(frame),data['cap'],2)
            assert np.isin(kind,[0,1,2]).all() and not m[:,kind==0].any()
            # No slot may be reused after a disappearance.
            assert np.all(((~m[:-1])&m[1:]).sum(0)+m[0].astype(int)<=1)
            counters['longest_track']=max(counters['longest_track'],int(m.sum(0).max()))
            counters['eligible_frames_by_owner' if compatible(t) else 'native_frames_by_owner']+=len(m)
            for j,i in enumerate(frame):
                v=uv[j,m[j]]*np.array([r,-r])+centers[j];pixels=np.rint(v).astype(int)
                assert np.abs(pixels-v).max()<.001 and len(np.unique(pixels,axis=0))==len(pixels)
                observed=observations(root,key,i);assert observed is not None
                assert not (observed['outline']&observed['structure']).any()
                assert not ((observed['outline']|observed['structure'])&~observed['region']).any()
                for k,typ in [(1,'outline'),(2,'structure')]:
                    xy=pixels[kind[m[j]]==k];assert observed[typ][xy[:,1],xy[:,0]].all()
                    counters[typ+'_points']+=len(xy)
    print(json.dumps(counters))
if __name__=='__main__':audit(sys.argv[1])
