"""Paired 2^5 intervention study with delayed ground-truth targets."""
import csv
from itertools import product
import numpy as np
from scipy.ndimage import gaussian_filter1d
from study import D, simulate, extract
from rolling import mlp
from ordered import forecast

flags = ['irregular','reverse','relight','drop','jitter']
seconds = [-1,-.3,0,.2,.5,1,2,3,5,10,15,30,60,90,110]
event = 3899
anchors = event+np.rint(np.array(seconds)*30).astype(int)


def variants(seed):
    rng = np.random.default_rng(seed)
    params = rng.uniform(-1,1,(1,D))
    v,c,_,_ = simulate(params,[seed],True)
    v,c = v[0],c[0]
    n = len(c)
    # Irregular smooth screen-space displacement. Causal prediction has no
    # access to the deterministic generator, event time or intervention codes.
    drift = gaussian_filter1d(rng.normal(size=(n,2)),24,axis=0)*35
    switch = rng.choice([.52,1.65])
    lost = rng.random(n)<.12
    jitter = rng.uniform(-.43,.43,n)
    # Nominal-time labels. Readouts lag by up to 0.86 frame, never lead.
    for bits in product([0,1],repeat=5):
        irregular,reverse,light,drop,delay = bits
        truth = c.copy()
        if irregular:
            truth[:,:2] += drift
        if reverse:
            truth[event:,:2] = 2*truth[event,:2]-truth[event:,:2]
        if light:
            truth[event:,2] = np.clip(truth[event:,2]*switch,0,1)
            truth[event:,3:] *= switch
        h = truth.copy()
        missing = ~np.isfinite(v[:,0])
        if delay:
            h[1:] += (truth[:-1]-truth[1:])*(.43+jitter[1:,None])
            missing[1:] |= ~np.isfinite(v[:-1,0])
        if drop:
            missing |= lost
        h[missing] = np.nan
        yield bits,h,truth


def features(h,times,w):
    history = np.stack([h[t-29:t+1] for t in times])
    short = mlp(extract(history),w,1)[:,:3]
    long = np.stack([forecast(h[:t+1],3600) for t in times])
    # Linear slope in the latest visible samples, in nominal time.
    a = np.arange(-29,1)
    present = np.isfinite(history[:,:,0])
    recent = history[:,:,:3]-history[:,[-1],:3]
    candidates = [short,long]
    for length in (6,15,30):
        mask = present & (a>-length)
        centered = (a-(mask*a).sum(1,keepdims=True)/mask.sum(1,keepdims=True))*mask
        slope = np.einsum('ij,ijk->ik',centered,np.nan_to_num(recent))
        candidates.append(15*slope/np.maximum(1,(centered**2).sum(1,keepdims=True)))
    return np.stack(candidates,axis=2)


def generate(start,n,w):
    records = []
    for seed in range(start,start+n):
        for bits,h,truth in variants(seed):
            times = anchors[np.isfinite(h[anchors,0])]
            if not len(times):
                continue
            x = features(h,times,w)
            # Forecast absolute future observations relative to the available anchor.
            y = truth[times+15,:3]-h[times,:3]
            for t,a,b in zip(times,x,y):
                records.append(np.r_[seed,bits,t-event,a.ravel(),b])
    return np.asarray(records)


if __name__=='__main__':
    with np.load('mlp.npz') as archive:
        w = dict(archive)
    for name,seed,n in [('train',1200000,32),('valid',1300000,16),('test',1400000,48)]:
        data = generate(seed,n,w)
        np.save(name+'.npy',data)
        print(name,data.shape,flush=True)
