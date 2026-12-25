"""Teacher state vectors only. No images or optical flow."""
import numpy as np
from scipy.spatial.transform import Rotation
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler


def norm(x):
    return np.linalg.norm(x, axis=-1)


def scene(seed):
    rng = np.random.default_rng(seed)
    u = rng.uniform
    count = 5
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
        y = 255*np.minimum(1,albedo*gain)
        states.append((xy,y,seen,np.c_[xy,p[:,2],normal,facing,d,cosine,gain,y]))
    # Eligibility uses only past/current visibility. Predict even through occlusion.
    keep = np.logical_and.reduce([s[2] for s in states[:-1]])
    x = np.column_stack([static]+[s[3] for s in states[:-1]])
    z = np.stack([np.c_[s[0],s[1]] for s in states])
    v = np.diff(z,axis=0)
    x = np.column_stack([x,*v[:-1],*np.diff(v[:-1],axis=0)])
    return [a[keep] for a in (x,v[-1],v[-2],v[-2]-v[-3],states[-1][2])]


def dataset(start, count):
    rows = []
    for seed in range(start,start+10000):
        sample = scene(seed)
        if sample is not None:
            rows.append(sample)
        if len(rows)==count:
            break
    assert len(rows)==count
    return [np.concatenate(a) for a in zip(*rows)]


def score(label, prediction, truth, visible):
    err = prediction-truth
    print(label, 'all / visible next frame: EPE px, Y MAE')
    for m in (np.ones_like(visible),visible):
        print(len(err[m]),round(norm(err[m,:2]).mean(),5),round(abs(err[m,2]).mean(),5))


if __name__=='__main__':
    x,t,v,acc,_ = dataset(0,160)
    a,b,c,d,vis = dataset(10000,40)
    print('training points',len(x),'features',x.shape[1])
    score('hold',0*b,b,vis)
    score('constant change',c,b,vis)
    score('constant acceleration',c+d,b,vis)
    xs = StandardScaler().fit(x)
    ys = StandardScaler().fit(t-v)
    inputs = xs.transform(x)
    answers = ys.transform(t-v)
    model = MLPRegressor(hidden_layer_sizes=(48,32),batch_size=512,random_state=317,
                         learning_rate_init=.002,activation='tanh')
    for epoch in range(1,31):
        model.partial_fit(inputs,answers)
        if epoch in (1,10,30):
            pred = c + ys.inverse_transform(model.predict(xs.transform(a)))
            score('epoch '+str(epoch),pred,b,vis)
    np.savez('weights.npz',xm=xs.mean_,xs=xs.scale_,ym=ys.mean_,ys=ys.scale_,
             **{'w'+str(i):w for i,w in enumerate(model.coefs_)},
             **{'b'+str(i):w for i,w in enumerate(model.intercepts_)})
