from changes import *
with np.load('mlp.npz') as archive:
    w = dict(archive)
for bits,h,truth in variants(1700003):
    valid = anchors[np.isfinite(h[anchors,0])]
    t = valid[len(valid)//2]
    before = features(h,np.array([t]),w)
    h[t+1:] = 9999
    np.testing.assert_allclose(features(h,np.array([t]),w),before)
    assert np.isfinite(before).all()
print('32 future-isolation checks passed')
seen = set()
for name in ('train','valid','test'):
    data = np.load(name+'.npy')
    assert np.isfinite(data).all()
    assert len(np.unique(data[:,1:6],axis=0))==32
    seeds = set(data[:,0])
    assert not seeds.intersection(seen)
    seen.update(seeds)
    print(name,len(seeds),len(data))
