"""Same-instant supervised reconstruction. All controls are normalized to [0,1]."""
import numpy as np
from sklearn.neural_network import MLPRegressor

groups = dict(light=list(range(10)), surface=[10,11], material=[12,13,14,15],
              shadow=[16,17], camera=[18,19])
pixel = [20,21,22]

def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)

def teacher(x):
    def direction(i):
        return unit(np.c_[2*x[:,i:i+2]-1, np.ones(len(x))])
    n = direction(10)
    eye = unit(np.c_[2*x[:,18]-1, np.zeros(len(x)), np.ones(len(x))])
    pigment = x[:,12:15]
    rgb = .09*pigment
    for j in range(2):
        k = 5*j
        ray = direction(k)
        color = .4+.6*np.c_[x[:,k+3], np.ones(len(x)), x[:,k+4]]
        diffuse = (n*ray).sum(1).clip(0)
        gloss = .25*x[:,15]*(n*unit(ray+eye)).sum(1).clip(0)**16
        power = 1.5*x[:,k+2]*x[:,16+j]*(diffuse>0)
        rgb += power[:,None]*color*(pigment*diffuse[:,None]+gloss[:,None])
    r,g,b = (rgb*(.6+.8*x[:,19:20])).clip(0,1).T
    y = .299*r+.587*g+.114*b
    return np.c_[x,y,.492*(b-y),.877*(r-y)]

def sample(seed, stage, count):
    rng = np.random.default_rng(seed)
    x = rng.random((count,20))
    if stage<2:
        active = np.argsort(rng.random(x.shape),axis=1)[:,: [1,5][stage]]
        keep = np.zeros_like(x,bool)
        np.put_along_axis(keep,active,True,axis=1)
        x[~keep] = .5
    return teacher(x)

def fit(name, targets, hidden=(), seed=0):
    cols = sorted(set(range(23))-set(targets)-set(hidden))
    net = MLPRegressor(hidden_layer_sizes=(64,48),batch_size=256,learning_rate_init=.002,random_state=seed)
    scale = 255 if targets[0]>=20 else 1
    def predict(a):
        return net.predict(2*a[:,cols]-1).reshape(len(a),-1)/3
    for stage in range(3):
        data = np.vstack([sample(10+i,i,6000 if i==stage else 1000)
                          for i in range(stage+1)])
        val = sample(20+stage,stage,1600)
        errors = []
        for epoch in range(120):
            net.partial_fit(2*data[:,cols]-1,(3*data[:,targets]).squeeze())
            errors.append(abs(predict(val)-val[:,targets]).mean())
            window = errors[-6:]
            if epoch>=24 and np.ptp(window)<=.001+.06*np.mean(window):
                break
        else:
            print(name,'STOP',stage,window)
            return
        print(name,stage,epoch+1,'val mean/span',np.round([np.mean(window),np.ptp(window)],6))
    test = sample(30,2,5000)
    err = abs(predict(test)-test[:,targets])*scale
    print(name,'test MAE',round(err.mean(),5),'channels',err.mean(0).round(4),
          'p95',round(np.percentile(err,95),4),'constant',round(abs(test[:,targets]-np.median(data[:,targets],0)).mean()*scale,5))
    if name=='C':
        np.savez('model.npz', **{f'w{i}':w for i,w in enumerate(net.coefs_)},
                 **{f'b{i}':b for i,b in enumerate(net.intercepts_)})
        t = np.arange(3600)[:,None]/30
        rng = np.random.default_rng(42)
        seq = teacher(.5+.49*np.sin(t*rng.uniform(.1,2,20)+rng.uniform(0,6.28,20)))
        print('120s MAE by 10s',abs(predict(seq)-seq[:,pixel]).reshape(12,-1).mean(1).round(5)*255)
        for group,idx in groups.items():
            x = test[:,:20].copy()
            x[:,idx] = 1-x[:,idx]
            twin = teacher(x)
            assert np.array_equal(np.delete(test[:,:20],idx,1),np.delete(x,idx,1))
            print(group,'paired floor / full MAE',
                  round(abs(twin[:,pixel]-test[:,pixel]).mean()*127.5,4),
                  round((err.mean()+abs(predict(twin)-twin[:,pixel]).mean()*255)/2,4))
    return True

if __name__=='__main__':
    if not fit('C',pixel):
        raise SystemExit(1)
    fit('C2',pixel,seed=1)
    fit('A',[20])
    fit('B',[21,22])
    for letter,key in zip('DEFG',groups):
        fit(letter,groups[key])
    for key,idx in groups.items():
        fit('H-'+key,pixel,idx)
