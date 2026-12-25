"""Condition perturbation and model mismatch audit. Run beside residual_cross."""
from residual_cross import sample,datasets,mae,np
from sklearn.preprocessing import PolynomialFeatures
from scipy.linalg import solve

poly=PolynomialFeatures(2,include_bias=False,interaction_only=True)
def scene(a,case,seed):
    rng=np.random.default_rng(seed)
    x,r,p=sample(a,['shadow','reflection','halo'])
    signal=x[0][:,0]
    target=(p.ravel()+r).clip(0,1)**2.2
    if 'curve' in case:
        # Unmodeled local response driven by the pre-correction signal.
        target=(target+.085*np.exp(-((signal-.36)/.13)**2)).clip(0,1)
    obs=target**(1/2.2)
    if 'noise' in case:
        obs=(obs+rng.normal(0,3/255,len(obs))).clip(0,1)
    z=np.column_stack([v[:,1:] for v in x])
    if 'wrong' in case:
        bad=np.repeat(rng.random(len(a))<.1,3)
        z[bad,:2]=1-z[bad,:2]
    if 'extra' in case:
        z=np.c_[z,z[:,0],z[:,4]+.001*rng.normal(size=len(z)),rng.random(len(z))]
    return z,signal,target,obs

def train(data):
    z,s,_,obs=data
    # use one pixel in three, keep RGB together
    keep=(np.arange(len(s))//3%3==0)&(obs>.025)&(obs<.975)
    A=poly.fit_transform(z[keep])
    b=obs[keep]**2.2-s[keep]
    plain=np.linalg.lstsq(A,b,rcond=1e-8)[0]
    w=np.ones(len(b))
    for _ in range(6):
        lhs=A.T*w
        robust=solve(lhs@A+.002*np.eye(A.shape[1]),lhs@b,assume_a='pos')
        w=np.minimum(1,.018/np.maximum(1e-8,abs(b-A@robust)))
    return np.stack([plain,robust],axis=1)

def predict(data,coef):
    z,s,_,_=data
    return s[:,None]+np.vstack([poly.transform(row)@coef for row in np.array_split(z,20)])

def bins(data,pred):
    z,s,target,obs=data
    idx=np.minimum((s*25).astype(int),24)
    diff=obs**2.2-pred
    valid=(obs>.025)&(obs<.975)
    return np.array([np.median(diff[m]) if (m:=valid&(idx==j)).sum()>=40 else 0 for j in range(25)])

def check(data,pred,lut):
    z,s,target,obs=data
    corr=np.interp(s,(np.arange(25)+.5)/25,lut)
    before=pred.clip(0,1)**(1/2.2)
    after=(pred+corr).clip(0,1)**(1/2.2)
    return mae(obs-before)-mae(obs-after),after

def trial(case,seed):
    data=[scene(a,case,seed+i) for i,a in enumerate(datasets)]
    coef=train(data[0])
    fits=[predict(d,coef) for d in data[1:]]
    lut=bins(data[1],fits[0][:,1])
    gain,_=check(data[2],fits[1][:,1],lut)
    _,revised=check(data[3],fits[2][:,1],lut)
    z,s,target,_=data[3]
    answer=target**(1/2.2)
    a,b=fits[2].clip(0,1).T**(1/2.2)
    return [mae(answer-s.clip(0,1)**(1/2.2)),mae(answer-a),mae(answer-b),gain,float(gain>.25),mae(answer-(revised if gain>.25 else b))]
if __name__=='__main__':
    for case in ['clean','noise','wrong','extra','noise wrong extra','curve','curve noise wrong extra']:
        scores=np.array([trial(case,s) for s in [100,200,300]])
        print(case,'average',scores.mean(0).round(4),'range final',scores[:,-1].min(),scores[:,-1].max(),flush=True)
