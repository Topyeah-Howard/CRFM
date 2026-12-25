"""Independent replication of the short-motion and long-luminance choice."""
from ordered import forecast
from rolling import mlp
from study import *
with np.load('mlp.npz') as archive:
    model = dict(archive)
rng = np.random.default_rng(44321)
settings = rng.uniform(-1,1,(96,D))
scores = []
for start in range(0,96,12):
    v,c,_,_ = simulate(settings[start:start+12],950000+np.arange(start,start+12),True)
    for j,track in enumerate(v):
        for t in range(3599,7200,150):
            if not np.isfinite(track[t,0]):
                continue
            target = c[j,t+15,:3]-c[j,t,:3]
            short = mlp(extract(track[None,t-29:t+1]),model,1)[0,:3]
            long = forecast(track[:t+1],3600)
            small = forecast(track[:t+1],300)
            for label,z in enumerate([short,small,long,np.r_[short[:2],long[2]]]):
                e = z-target
                scores.append([start+j,label,np.linalg.norm(e[:2]),255*abs(e[2])])
e = np.array(scores)
for j,name in enumerate(['short MLP','10s ordered','120s ordered','combined']):
    z = e[e[:,1]==j,2:]
    print(name,len(z),z.mean(0),np.percentile(z,95,axis=0))
