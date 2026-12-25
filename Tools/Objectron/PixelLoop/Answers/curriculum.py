"""Teacher state vectors only. No images or optical flow."""
import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def norm(x):
    return np.linalg.norm(x, axis=-1)


def scene(seed, level):
    rng = np.random.default_rng(seed)
    u = rng.uniform
    count = 1 if level < 3 else 4
    ids = np.repeat(np.arange(count), 160)
    n = rng.normal(size=(len(ids), 3))
    n /= norm(n)[:, None]
    radius = u(.32, .74, count)
    base = u([-1.6,-1,4],[1.6,1,8],(count,3))
    axis = rng.normal(size=(count,3))
    axis /= norm(axis)[:,None]
    spin = axis*u(-.15,.15,(count,1))
    velocity = u(-.09,.09,(count,3))
    accel = u(-.012,.012,(count,3))
    camera = u(-.06,.06,3)
    lamp = u([-3,-3,0],[3,3,4])
    drift = u(-.22,.22,3)
    pigment = u(.25,.95,(count,3))[ids]
    detail = np.sin(n*u(14,70,(count,3))[ids]).prod(1)
    rgb = pigment*(.72+.28*detail[:,None])
    albedo = rgb @ [0.299,0.587,0.114]
    static = np.c_[albedo,.492*(rgb[:,2]-albedo),.877*(rgb[:,0]-albedo)]
    if level == 1:
        spin *= 0
        accel *= 0
        velocity[:,2] = 0
        rgb = pigment
        albedo = rgb @ [0.299,0.587,0.114]
        static = np.c_[albedo,.492*(rgb[:,2]-albedo),.877*(rgb[:,0]-albedo)]
    if level < 3:
        camera *= 0
    if level < 4:
        drift *= 0
    other = u([-3,-3,0],[3,3,4],(2,3))
    speeds = u(-.2,.2,(2,3))
    states = []
    for t in range(-3,2):
        centers = base + (velocity-camera)*t + .5*accel*t*t
        distances = norm(centers[:,None]-centers)
        if np.any(np.triu(distances < radius[:,None]+radius,1)):
            return None
        normal = Rotation.from_rotvec(spin[ids]*t).apply(n)
        p = centers[ids] + radius[ids,None]*normal
        xy = 160*p[:,:2]/p[:,2:]
        ray = p/norm(p)[:,None]
        facing = -(ray*normal).sum(1)
        along = ray @ centers.T
        disc = radius**2 - (norm(centers)**2-along**2)
        blocked = ((disc>0) & (along>0) &
                   (along-np.sqrt(np.maximum(0,disc)) < norm(p)[:,None]-1e-6) &
                   (ids[:,None]!=np.arange(count))).any(1)
        seen = (facing>0) & ~blocked & (np.abs(xy)<[96,72]).all(1)
        light = lamp + (drift-camera)*t-p
        d = norm(light)
        cosine = (light*normal).sum(1)/d
        gain = .16 + 1.45*np.maximum(cosine,0)/(1+.035*d*d)
        radiance = rgb*gain[:,None]
        if level >= 5:
            # Broad diffuse fill from an extended sky hemisphere.
            radiance += rgb*(.16+.14*normal[:,1:2])
        if level >= 6:
            for source, speed, tint in zip(other,speeds,[[1,.48,.2],[.2,.56,1]]):
                vec = source+(speed-camera)*t-p
                dist = norm(vec)
                strength = .95*np.maximum((vec*normal).sum(1)/dist,0)/(1+.035*dist**2)
                radiance += rgb*strength[:,None]*tint
        luma = np.array([.299,.587,.114])
        y = 255*(np.minimum(radiance,1) @ luma)
        if level >= 7:
            # Sparse screen-space highlight spread, evaluated only at sample sites.
            bright = np.maximum(radiance @ luma - .65,0)*seen
            j = bright>0
            if j.any():
                from scipy.spatial.distance import cdist
                halo = np.exp(-cdist(xy,xy[j],'sqeuclidean')/72) @ bright[j]
                y = np.minimum(255,y+22*halo)
        states.append((xy,y,seen,np.c_[xy,p[:,2],normal,facing,d,cosine,gain,y]))
    # Eligibility uses only past/current visibility. Predict even through occlusion.
    keep = np.logical_and.reduce([s[2] for s in states[:-1]])
    x = np.column_stack([static]+[s[3] for s in states[:-1]])
    z = np.stack([np.c_[s[0],s[1]] for s in states])
    v = np.diff(z,axis=0)
    x = np.column_stack([x,*v[:-1],*np.diff(v[:-1],axis=0)])
    return [a[keep] for a in (x,v[-1],v[-2],v[-2]-v[-3],states[-1][2])]


def dataset(start, count, level):
    rows = []
    for seed in range(start,start+10000):
        sample = scene(seed, level)
        if sample is not None:
            rows.append(sample)
        if len(rows)==count:
            break
    assert len(rows)==count
    return [np.concatenate(a) for a in zip(*rows)]


# Fixed scales avoid changing the network's coordinate system on promotion.
def features(data):
    x,t,v,acc,visible = data
    # Only projected coordinate and brightness answers, including differences.
    z = x[:,3:47].reshape(-1,4,11)[:,:,[0,1,10]]
    return np.c_[z.reshape(len(x),12)/np.tile([96,72,255],4),
                 x[:,-15:]/np.repeat([4.,4.,4.,.5,.5],3)/np.tile([1,1,3],5)], t,v,acc


scale = np.array([.03,.03,1.])


def evaluate(net, data):
    x,t,v,a = data
    err = (a if net is None else a+net.predict(x)*scale) + v-t
    return np.array([norm(err[:,:2]).mean(),abs(err[:,2]).mean()])


if __name__ == '__main__':
    rng = np.random.default_rng(317)
    net = MLPRegressor(hidden_layer_sizes=(48,32),batch_size=256,random_state=317,
                       learning_rate_init=.001,activation='tanh')
    past, tests = [], []
    for level in range(1,8):
        x,t,v,acc = features(dataset(0,80,level))
        val = features(dataset(10000,24,level))
        tests.append(features(dataset(30000,40,level)))
        batch = np.c_[x,(t-v-acc)/scale]
        train = batch
        if past:
            pool = np.concatenate(past)
            train = np.vstack([batch,pool[rng.integers(len(pool),size=len(batch)//2)]])
        past.append(batch)
        history = []
        for epoch in range(1,101):
            rng.shuffle(train)
            net.partial_fit(train[:,:-3],train[:,-3:])
            history.append(evaluate(net,val))
            if epoch>=20:
                recent = np.array(history[-5:])
                if np.all(np.ptp(recent,axis=0) <= .05*recent.mean(0)+[.002,.04]):
                    break
        else:
            print('unstable',level,history[-1])
            break
        print(level,epoch,len(x),'validation',history[-1],flush=True)
    np.savez('stages.npz',**{'w'+str(i):w for i,w in enumerate(net.coefs_)},
             **{'b'+str(i):b for i,b in enumerate(net.intercepts_)})
    for i,test in enumerate(tests):
        print('test',i+1,len(test[0]),'constant acceleration',evaluate(None,test),
              'final model',evaluate(net,test))
