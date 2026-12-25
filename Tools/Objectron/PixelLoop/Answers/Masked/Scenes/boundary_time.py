"""Causal boundary classification on sampled linear RGB profiles."""
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score,precision_score,recall_score
labels=['texture','surface','shadow','visibility']
def sequence(seed,stage,jitter=0):
    rng=np.random.default_rng(seed)
    t=np.arange(601)/5
    x=np.arange(-16,17)
    rows=[]
    for kind in range(3):
        for _ in range(5):
            phase=rng.uniform(0,6,8)
            motion=6*np.sin(.71*t+phase[0])
            rel=rng.uniform(2,8)*np.sin(rng.uniform(.3,1.4)*t+phase[1])
            edge=motion+(rel if kind else 0)
            # Background points swept by the foreground silhouette.
            swept=np.abs(np.diff(rel,prepend=rel[0])) if kind==1 else np.zeros(len(t))
            u=x+edge[:,None]-motion[:,None]
            def material(z,i):
                return .65+.14*np.sin(z*.88+phase[i])+.11*np.cos(z*1.62+phase[i+1])
            left=material(u,2)
            right=material(u-rel[:,None],4) if kind==1 else material(u,2)
            tint=rng.uniform(.45,1,3)
            tint2=rng.uniform(.45,1,3) if kind!=2 and (stage==0 or rng.random()<.5) else tint
            ratio=rng.uniform(.35,.8)
            mix=np.clip(.5+x/rng.uniform(1,4),0,1)[None,:,None]
            rgb=left[:,:,None]*tint*(1-mix)+right[:,:,None]*tint2*ratio*mix
            if stage>=1: rgb*=1+.23*np.sin(t[:,None,None]*.69+phase[6])
            if stage==2:
                other=12*np.cos(.87*t+phase[7])
                rgb*=1-.38*np.clip((x[None,:,None]-other[:,None,None])/4,0,1)
            rgb=(rgb+rng.normal(0,[.004,.012,.023][stage],rgb.shape)).clip(0,1)
            if jitter:
                offset=np.random.default_rng(seed+len(rows)*1000).normal(0,jitter,(len(t),1))
                xp=(x+offset).clip(-16,16)+16
                lo=xp.astype(int)
                a0=rgb[np.arange(len(t))[:,None],lo]
                a1=rgb[np.arange(len(t))[:,None],np.minimum(lo+1,32)]
                rgb=a0+(a1-a0)*(xp-lo)[:,:,None]
            y=rgb@np.array([.299,.587,.114])
            a,b=rgb[:,:14].mean(1),rgb[:,-14:].mean(1)
            color=np.linalg.norm(a/a.sum(1,keepdims=True)-b/b.sum(1,keepdims=True),axis=1)
            spatial=np.c_[color,y[:,:14].std(1),y[:,-14:].std(1),y[:,13]-y[:,19],
                          abs(np.diff(y,axis=1)).mean(1)]
            past=[]
            for lag in [1,3,10,25]:
                for block in [y[:,:14],y[:,-14:]]:
                    z=(block-block.mean(1,keepdims=True))/(block.std(1,keepdims=True)+.01)
                    past.append(abs(z-np.roll(z,lag,0)).mean(1))
            target=np.column_stack([np.full(len(t),kind==i) for i in range(3)]+[swept>=.35])
            rows.append(np.c_[spatial,np.array(past).T,target][25:])
    return np.vstack(rows)

def train():
    history=[]
    for stage in range(3):
        history.extend(sequence(s+10*stage,stage) for s in [10,11,12])
        tr=np.vstack(history)
        val=sequence(100+stage,stage)
        for k in [5,13]:
            model=ExtraTreesClassifier(n_estimators=48,min_samples_leaf=10,random_state=71)
            model.fit(tr[:,:k],tr[:,-4:])
            y=val[:,-4:]
            p=model.predict(val[:,:k])
            print('stage',stage,k,'validation F1',f1_score(y,p,average=None).round(3))
            if k==13 and f1_score(y,p,average='macro')<.65:
                raise RuntimeError('validation failed')
            if stage==2:
                test=np.vstack([sequence(s,2) for s in [201,202,203]])
                y=test[:,-4:]
                p=model.predict(test[:,:k])
                for fn in [precision_score,recall_score,f1_score]:
                    print(k,fn.__name__,fn(y,p,average=None,zero_division=0).round(4))
if __name__=='__main__': train()
