"""Train on known residual displacement labels. No real labels enter fitting."""
from tracks import measure,cv,np
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import balanced_accuracy_score
names=['47','28','39','new31','new4','new12']
def sequence(seed,stage):
    rng=np.random.default_rng(seed)
    y,x=np.mgrid[:96,:128].astype('f')
    base=rng.normal(size=x.shape).astype('f')
    base=cv.GaussianBlur(base,(0,0),1.3)
    texture=125+base/base.std()*22+38*(np.sin(x*.13+y*.08)>0)
    p=rng.uniform([24,24],[104,72],(24,2)).astype('f')
    out=[]
    for t in np.arange(0,120,.2):
        mode=int(t*5+.5)%4
        if stage==0: mode%=2
        if stage==1: mode%=3
        shift=np.float32([3*np.sin(.62*t),2*np.cos(.32*t)])
        a=cv.remap(texture.astype("f"),x-np.float32(6*np.sin(t*.4)),y,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)
        b=cv.remap(a,x-shift[0],y-shift[1],cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)
        if mode in (1,3): b=b*(1+.15*np.cos(.41*t))+6*np.sin(t)
        if mode in (2,3): b*=1-.36*np.clip((x-60-33*np.sin(t*.9)+.2*(y-48))/6,0,1)
        a,b=[(f+rng.normal(0,1.6,f.shape)).clip(0,255).astype('u1') for f in (a,b)]
        residual=rng.normal(0,1.15,p.shape).astype('f')
        residual[:12]=0
        seedflow=shift-residual
        z,d,g=measure(a,b,p,seedflow)
        gain=np.sum(d*residual,1)/np.maximum(.01,np.sum(d*d,1))
        out.append(np.c_[z,d,g,residual,gain.clip(0,1),np.arange(len(p))>=12,np.full(len(p),mode)])
    return np.vstack(out)

def train():
    history=[]
    for stage in range(3):
        history.append(sequence(37,stage))
        a=np.vstack(history)
        model=ExtraTreesRegressor(n_estimators=32,max_depth=12,min_samples_leaf=20,random_state=4)
        model.fit(a[:,:9],a[:,14:16])
        v=sequence(59,stage)
        gain,prob=model.predict(v[:,:9]).T
        corrected=v[:,9:11]*(gain*v[:,11])[:,None]
        error=np.linalg.norm(v[:,12:14]-corrected,axis=1)
        ba=balanced_accuracy_score(v[:,15],prob>.5)
        print('stage',stage,'balanced accuracy',ba,'EPE',error.mean(),'base',np.linalg.norm(v[:,12:14],axis=1).mean())
        if ba<.8 or error.mean()>.55: raise RuntimeError('stage failed')
    test=sequence(91,2)
    gain,prob=model.predict(test[:,:9]).T
    for i in range(4):
        m=test[:,16]==i
        print('mode',i,'BA',balanced_accuracy_score(test[m,15],prob[m]>.5),'false shift',np.mean(prob[m&(test[:,15]==0)]>.5))
    return model

def check(model):
    pooled=[]
    for name in names:
        a=np.load(name+'-tracks.npy')
        gain=model.predict(a[:,5:14])[:,0]
        d=a[:,14:16]*a[:,16:17]
        seed=a[:,3:5]
        e=np.stack([np.linalg.norm(f-a[:,-2:],axis=1) for f in [a[:,1:3],seed,seed+d,seed+d*gain[:,None]]],1)
        pooled.append(e)
        print(name,len(e),e.mean(0),np.percentile(e,95,axis=0))
    e=np.vstack(pooled)
    print('pooled',len(e),e.mean(0),np.percentile(e,95,axis=0))
if __name__=='__main__':
    import os,time
    model=train()
    for _ in range(240):
        if os.path.exists('new12-tracks.npy'): break
        time.sleep(2)
    check(model)
