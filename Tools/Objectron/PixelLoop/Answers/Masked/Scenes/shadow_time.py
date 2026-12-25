"""Answer-supervised test of persistent texture evidence at tracked sites."""
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score
from scipy.ndimage import gaussian_filter

def sample(seed,mode):
    rng=np.random.default_rng(seed)
    n=24
    x,y=np.meshgrid(np.arange(-6,7),np.arange(-6,7))
    tex=gaussian_filter(rng.normal(size=(n,13,13)),(0,1.25,1.25))
    tex=125+tex/tex.std()*18
    loc=np.linspace(-22,22,n)[:,None,None]
    def observe(t):
        light=1+.24*np.sin(2.3*t) if mode&1 else 1
        shadow=1-.48*np.clip((x+loc+np.sin(.3*t)*y-25*np.sin(1.55*t))/4,0,1) if mode&2 else 1
        return np.clip(tex*light*shadow+rng.normal(0,2,tex.shape),0,255)
    def norm(a):
        return (a-a.mean((1,2),keepdims=True))/(a.std((1,2),keepdims=True)+1)
    def score(a,b):
        d=a-b
        return np.c_[abs(d.mean((1,2))),d.std((1,2)),np.mean(abs(norm(a)-norm(b)),(1,2))]
    rows=[]
    prev=observe(0)
    template=norm(prev)
    for j in range(1,601):
        now=observe(j/5)
        label=rng.permutation(np.arange(n)%2)
        dx=rng.choice([-1,1],n)*label
        dy=rng.integers(-1,2,n)*label
        patch=now[np.arange(n)[:,None,None],6+y[2:-2,2:-2]+dy[:,None,None],6+x[2:-2,2:-2]+dx[:,None,None]]
        crop=prev[:,2:-2,2:-2]
        ref=template[:,2:-2,2:-2]
        rows.append(np.c_[score(crop,patch),score(norm(crop),ref),score(norm(patch),ref),label])
        # Independent known correspondence for the next template update.
        template+=.04*(norm(now)-template)
        prev=now
    return np.vstack(rows)

if __name__=='__main__':
    train=np.vstack([sample(80+i,i) for i in range(4)])
    tests=[sample(421+i,i) for i in range(4)]
    for k in [3,9]:
        net=ExtraTreesClassifier(n_estimators=32,min_samples_leaf=20,random_state=7)
        net.fit(train[:,:k],train[:,-1])
        for i,a in enumerate(tests):
            p=net.predict(a[:,:k])
            print(k,i,'BA FPR FNR',balanced_accuracy_score(a[:,-1],p),p[a[:,-1]==0].mean(),1-p[a[:,-1]==1].mean())
