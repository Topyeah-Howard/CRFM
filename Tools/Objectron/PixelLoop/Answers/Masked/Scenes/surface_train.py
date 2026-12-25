from surface_cues import *
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from calibrate import names

def scene(seed,stage):
    rng=np.random.default_rng(seed)
    y,x=np.mgrid[:144,:224].astype('f')
    texture=[]
    for i in range(2):
        noise=cv.GaussianBlur(rng.normal(size=x.shape).astype('f'),(0,0),1.2)
        texture.append(122+noise/noise.std()*27)
    tint=rng.uniform(.7,1.2,(2,3))
    phase=rng.uniform(0,6)
    def image(t):
        cam=6*np.sin(.7*t)
        pos=cam+40*np.sin(.96*t+phase)
        mask=abs(x-112-pos)<39
        out=np.zeros((*x.shape,3))
        for i,dx in enumerate([cam,pos]):
            tex=cv.remap(texture[i],x-np.float32(dx),y,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)
            color=tint[i] if stage!=1 else tint[0]
            if stage: tex*=np.where(x-dx<110,.66,1)
            out[mask==i]=tex[mask==i,None]*color
        shadow=110+80*np.sin(1.2*t)
        if stage>=2: out*=(1-.48*np.clip((x-shadow)/5,0,1))[:,:,None]
        return out.clip(0,255).astype('u1'),cam,pos,shadow
    rows=[]
    for t in range(1,121):
        a,c,p,sh=image(t)
        b,old,op,_=image(t-.1)
        u=rng.uniform([10,10],[214,134],(64,2))
        u[:32,0]=112+p+rng.choice([-39,39],32)+rng.uniform(-6,6,32)
        u[:,0]=u[:,0].clip(8,215)
        pair,occ,f,off,base,ok=cues(a,b,u)
        fg=abs(u[:,0]-112-p)<39
        same=(abs(u[:,0,None]+off[:,:,0]-112-p)<39)==fg[:,None]
        hidden=(~fg)&(abs(u[:,0]+old-c-112-op)<39)
        dx=np.where(fg,p,c)
        texture_edge=abs(u[:,0]-dx-110)<5
        shadow_edge=abs(u[:,0]-sh-2.5)<5
        rows.append((pair,occ,same,hidden,texture_edge,shadow_edge))
    return tuple(map(np.concatenate,zip(*rows)))

def train():
    history=[]
    models=[]
    for i in range(3):
        history.append(scene(40+i,i))
        pair,occ,same,hidden,*_=map(np.concatenate,zip(*history))
        models=[]
        for x,y in [(pair.reshape(-1,5),same.ravel()),(occ,hidden)]:
            model=ExtraTreesClassifier(n_estimators=24,min_samples_leaf=25,max_depth=12,random_state=73)
            model.fit(x,y)
            models.append(model)
        print('stage',i,len(occ))
    return models

def predict(models,pair,occ):
    return models[0].predict_proba(pair.reshape(-1,5))[:,1].reshape(pair.shape[:2]),models[1].predict_proba(occ)[:,1]

def synthetic(models):
    for i in range(3):
        pair,occ,same,hidden,tex,sh=scene(87+i,i)
        prob,risk=predict(models,pair,occ)
        print('test',i,'same AUC',roc_auc_score(same.ravel(),prob.ravel()),'occlusion AUC',roc_auc_score(hidden,risk),
              'recall/FPR at .25',(risk[hidden]>.25).mean(),(risk[~hidden]>.25).mean())
        for label,mask in [('texture',tex),('shadow',sh)]:
            if (label=='texture' and i>0) or i==2:
                m=mask[:,None]&same&(~hidden[:,None])
                print(label,'same rejected',m.sum(),(prob[m]<.5).mean())
def evaluate(models,preserve=False):
    pooled=[]
    for n in names:
        a=np.load(n+'-tracks.npy')
        data=np.load(n+'-cues.npz')
        pair,occ,f,off,base,ok=[data['arr_'+str(i)] for i in range(6)]
        scale=data['scale']
        prob,risk=predict(models,pair,occ)
        design=np.concatenate([np.ones((*off.shape[:2],1)),off/32],axis=2)
        prior=np.exp(-(pair[:,:,0]/40)**2)*prob
        if preserve:
            prior*=np.exp(-(pair[:,:,0]/40)**2).sum(1,keepdims=True)/prior.sum(1,keepdims=True).clip(1e-8)
        wt=prior
        for _ in range(3):
            lhs=design.transpose(0,2,1)*wt[:,None]
            coef=np.linalg.solve(lhs@design+np.diag([1e-6,.05,.05]),lhs@f)
            wt=prior/(1+(np.linalg.norm(design@coef-f,axis=2)/.5)**2)
        good=(wt.sum(1)>4)&(pair[:,0,0]<16)
        seed=a[:,3:5]
        results=[]
        for field,valid in [(base,ok),(coef[:,0],good),(coef[:,0],good&(risk<.25))]:
            delta=field-seed*scale
            use=valid&(np.linalg.norm(delta,axis=1)<1.5)
            results.append(np.linalg.norm(seed+.5*delta/scale*use[:,None]-a[:,-2:],axis=1))
        e=np.stack(results,axis=1)
        print(n,len(e),e.mean(0),np.percentile(e,95,axis=0))
        pooled.append(e)
    e=np.vstack(pooled)
    assert abs(e[:,0].mean()-2.50098584)<1e-6
    print('pooled',len(e),e.mean(0),np.percentile(e,95,axis=0))
if __name__=='__main__':
    models=train()
    synthetic(models)
    evaluate(models)
    evaluate(models,True)
