"""Order-independent teacher regression. Run alongside stress.py and unordered.py."""
import numpy as np
from sklearn.neural_network import MLPRegressor
from unordered import fit, error
from stress import scene


def example(seed):
    p,_,s,foot,r,lights,gap,_ = scene(seed,4,0)
    h = gap+r
    target = (foot-lights[:,:2])*h/(lights[:,2:]-h)
    count = (s>0).astype(int)+(s>=1-1e-8).astype(int)
    return p-foot,count,target


def features(q,count):
    if (count>0).sum()<3:
        raise ValueError('Insufficient shadow samples')
    center = np.average(q,axis=0,weights=count)
    angles = np.arange(32)*np.pi/16
    dirs = np.stack([np.cos(angles),np.sin(angles)])
    pieces = [center]
    for mask in (count>0,count==2):
        p = q[mask]-center
        pieces.append([len(p)/50])
        if len(p):
            support = (p@dirs).max(0)
            pieces.extend([p.mean(0),(p.T@p/len(p)).ravel(),support])
        else:
            pieces.append(np.zeros(38))
    return np.concatenate(pieces)


def encode(target,x):
    # Double-angle representation is invariant to swapping the lamps.
    u,v = (target[0]-target[1])/2
    d = np.hypot(u,v)
    return np.r_[target.mean(0)-x[:2],np.array([u*u-v*v,2*u*v])/max(d,1e-9)]


def decode(y,x):
    c = x[:2]+y[:2]
    a = .5*np.arctan2(y[3],y[2])
    delta = np.linalg.norm(y[2:])*np.array([np.cos(a),np.sin(a)])
    return np.stack([c+delta,c-delta])


def group(n):
    iou = (n==2).sum()/(n>0).sum()
    return int(iou>0)+int(iou>=.5)


def dataset(start,size):
    rows = []
    for seed in range(start,start+size):
        q,n,t = example(seed)
        for j in range(4):
            if j:
                q,t = [a[:,::-1]*[1,-1] for a in (q,t)]
            x = features(q,n)
            rows.append(np.r_[x,encode(t,x),group(n)])
    return np.array(rows)


def train():
    data = dataset(60000,4800)
    val = dataset(70000,600)[::4]
    net = MLPRegressor(hidden_layer_sizes=(96,48),activation='relu',random_state=317,
                       batch_size=128,learning_rate_init=.001)
    rng = np.random.default_rng(317)
    for g in range(3):
        cur = data[data[:,-1]==g]
        old = data[data[:,-1]<g]
        check = val[val[:,-1]==g]
        history = []
        for epoch in range(1,121):
            batch = cur
            if len(old):
                batch = np.vstack([cur,old[rng.integers(len(old),size=len(cur))]])
            net.partial_fit(batch[:,:80],batch[:,80:84]*5)
            residual = net.predict(check[:,:80])/5-check[:,80:84]
            history.append(np.linalg.norm(residual,axis=1).mean())
            if epoch>=20 and np.ptp(history[-6:])<.05*np.mean(history[-6:]):
                break
        print('stage scenes validation epochs encoded_error',g,len(cur)//4,len(check),epoch,history[-1],flush=True)
        if np.ptp(history[-6:])>=.05*np.mean(history[-6:]):
            raise RuntimeError('stage unstable')
    np.savez('pair.npz',**{f'w{i}':v for i,v in enumerate(net.coefs_)},
             **{f'b{i}':v for i,v in enumerate(net.intercepts_)})


def predict(q,n,w):
    x = features(q,n)
    h = x
    for j in range(2):
        h = np.maximum(0,h@w[f'w{j}']+w[f'b{j}'])
    return decode((h@w['w2']+w['b2'])/5,x)


def evaluate(start,w):
    rows = []
    for i in range(start,start+400):
        q,n,t = example(i)
        if np.linalg.norm(t,axis=1).min()<=.05:
            continue
        pooled = np.tile(q[n>0].mean(0),(2,1))
        learned = predict(q,n,w)
        geom = fit(q,n)
        rows.append([group(n),error(pooled,t),error(learned,t),error(geom,t)])
    rows = np.array(rows)
    for g in (-1,0,1,2):
        part = rows if g==-1 else rows[rows[:,0]==g]
        print(start,g,len(part),np.round(part[:,1:].mean(0),3),
              'learned p95',round(np.percentile(part[:,2],95),3),flush=True)


if __name__=='__main__':
    train()
    with np.load('pair.npz') as a:
        weights = dict(a)
    for seed in (54000,80000):
        evaluate(seed,weights)
