"""Causal per-track lag regression. Past targets never cross the forecast origin."""
from study import *


def forecast(h,n):
    # One fit for each independent trajectory. Five seconds of recent lags.
    v = h[-n:]
    ids = np.arange(len(v))
    valid = np.isfinite(v[:,0])
    # Carry last value forward for internal gaps. No future interpolation.
    last = np.maximum.accumulate(np.where(valid,ids,-1))
    past = v[last.clip(min=0),:3]
    lag = np.array([0,1,3,6,10,15,21,30,45,60,90,120,150])
    origins = np.arange(150,n-15,3)
    origins = origins[valid[origins]&valid[origins+15]&(last[origins-150]>=0)]
    if len(origins)<30:
        return np.zeros(3)
    a = np.r_[origins,n-1]
    diff = past[a[:,None]-lag]-past[a,None]
    z = diff[:,1:].transpose(2,0,1)
    y = (past[origins+15]-past[origins]).T
    # Independent models per channel with standardized ridge penalty.
    x = z[:,:-1]
    energy = np.square(x).sum((1,2))/x.shape[2]
    gram = x.transpose(0,2,1)@x + (.003*energy+1e-9)[:,None,None]*np.eye(x.shape[2])
    beta = np.linalg.solve(gram,x.transpose(0,2,1)@y[:,:,None])[:,:,0]
    return (z[:,-1]*beta).sum(1)


if __name__=='__main__':
    rng = np.random.default_rng(9001)
    rows = rng.uniform(-1,1,(96,D))
    ids = np.arange(900000,900096)
    err = []
    for i in range(0,len(rows),12):
        v,c,_,_ = simulate(rows[i:i+12],ids[i:i+12],True)
        for j,track in enumerate(v):
            for t in range(3599,7200,150):
                if not np.isfinite(track[t,0]):
                    continue
                truth = c[j,t+15,:3]-c[j,t,:3]
                for n in [300,450,900,1800,3600]:
                    residual = forecast(track[:t+1],n)-truth
                    err.append([i+j,n,np.linalg.norm(residual[:2]),abs(residual[2])*255])
    e = np.array(err)
    for n in np.unique(e[:,1]):
        sub = e[e[:,1]==n,2:]
        print(int(n),len(sub),sub.mean(0),np.percentile(sub,95,axis=0))
    def avg(n):
        return np.array([e[(e[:,0]==j)&(e[:,1]==n),2:].mean(0) for j in range(96)])
    delta = avg(3600)-avg(300)
    print('120s minus 10s equal track mean and 95% interval',delta.mean(0),
          np.percentile(delta[rng.integers(96,size=(2000,96))].mean(1),[2.5,97.5],axis=0))
