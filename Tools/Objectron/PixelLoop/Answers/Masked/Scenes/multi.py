"""Run beside scenes.py. Paired lighting interventions on a fixed visible surface."""
import base64, io
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from sklearn.neural_network import MLPRegressor
from scenes import scene,names,unit,N

weights=np.load(io.BytesIO(base64.b64decode(open('model.b64','rb').read())))
def base(x):
    h=2*x-1
    for i in range(3):
        h=h@weights[f'w{i}']+weights[f'b{i}']
        if i<2: h=h.clip(0)
    return h/3

def yuv(rgb):
    r,g,b=rgb.clip(0,1).T**(1/2.2)
    y=.299*r+.587*g+.114*b
    return np.c_[y,.492*(b-y),.877*(r-y)]

def render(seed,seconds=None):
    rng=np.random.default_rng(seed)
    a,b=rng.choice(names,2,replace=False)
    labels=np.zeros((N,N,N),np.uint8)
    labels[:,:10,:]=1
    labels[:,:,0]=2
    for j,name in enumerate([a,b]):
        mask=maximum_filter((scene(name,rng)==4).astype('u1'),2)[1::2,1::2,1::2]
        q=np.array(np.where(mask)).T
        q[:,1]-=q[:,1].min()
        q+= [rng.integers(5,32),10,1+j*35]
        q=q[(q[:,2]<N)&(q[:,2]>0)]
        assert not labels[tuple(q.T)].any()
        labels[tuple(q.T)]=3+j
    occ=labels>0
    i,j,k=np.where(occ)
    row=np.rint(j*.94-k*.34).astype(int)+26
    pix=i*104+row
    dep=np.full(N*104,-1)
    np.maximum.at(dep,pix,94*k+34*j)
    keep=(dep[pix]==94*k+34*j)
    far=np.zeros_like(dep,bool)
    far[pix[labels[i,j,k]==3]]=True
    p=np.c_[i,j,k][keep]
    idx=tuple(p.T)
    ids=labels[idx]
    pix=pix[keep]
    occluding=far[pix]&(ids==4)
    n=unit(-np.stack(np.gradient(gaussian_filter(occ.astype(float),.85)),axis=-1)[idx])
    colors=rng.uniform(.14,.95,(5,3))
    pigment=(colors[ids]+.085*np.sin(p@rng.uniform(.2,1,3))[:,None]).clip(.04,1)
    gloss=rng.uniform(.05,.85,5)[ids,None]
    exp=np.full_like(gloss,rng.uniform(.8,1.35))
    ambient=np.broadcast_to(rng.uniform(.07,.25,3),pigment.shape)
    rgb=pigment*ambient
    features=[pigment,gloss,exp,ambient,n]
    unblocked=[]
    floor=ambient[0].copy()
    for sign in [-1,1]:
        ray=unit(np.array([rng.uniform(-.85,.85),rng.uniform(.25,.95),sign]))
        if seconds is not None:
            phase=.105*seconds+sign*1.23
            ray=unit(np.array([np.cos(phase),.55+.25*np.sin(.3*phase),np.sin(phase)]))
        color=np.ones(3) if seed%2 else rng.uniform(.52,1,3)
        power=rng.uniform(.55,1.5)
        floor+=color*power*ray[1]
        vis=np.zeros_like(gloss)
        alt=vis.copy()
        for _ in range(3):
            d=unit(ray+rng.normal(0,.045,3))
            path=p[:,None,:]+1.6*n[:,None,:]+d*np.arange(1,106,1.5)[None,:,None]
            hit=map_coordinates(labels,path.transpose(2,0,1),order=0)
            other=(hit>=3)&(hit!=ids[:,None])
            vis[:,0]+=(~hit.any(1))/3
            alt[:,0]+=((hit==0)|other).all(1)/3
        diffuse=(n@ray).clip(0)[:,None]
        spec=(n@unit(ray+unit(np.array([0,.34,.94])))).clip(0)[:,None]**20
        features.extend([np.broadcast_to(color,pigment.shape),np.full_like(gloss,power),vis,diffuse,spec])
        unblocked.append(alt)
        rgb+=vis*power*color*(pigment*diffuse+.28*gloss*spec*(diffuse>0))
    x=np.hstack(features)
    alt=x.copy()
    alt[:,[15,22]]=np.hstack(unblocked)
    shadow=((alt[:,[15,22]]-x[:,[15,22]])*x[:,[16,23]]).sum(1)>1e-6
    # Approximate one bounce off a uniformly illuminated support plane.
    bounce=.22*colors[1]*floor*(1-n[:,1:2])*.5*np.exp(-abs(p[:,1:2]-10)/30)
    bounce[ids==1]=0
    direct=exp*rgb
    reflected=direct+exp*pigment*bounce
    bright=np.zeros((N*104,3))
    bright[pix]=(reflected-.65).clip(0)
    # Gaussian contribution from neighbors only. Remove kernel center exactly.
    impulse=np.zeros(17)
    impulse[8]=1
    center=gaussian_filter(impulse,2)[8]**2
    blur=gaussian_filter(bright.reshape(N,104,3),(2,2,0),mode='constant')
    halo=.32*(blur.reshape(-1,3)[pix]-center*bright[pix]).clip(0)
    obj=ids>=3
    take=np.r_[rng.choice(np.flatnonzero(obj),512),rng.choice(np.flatnonzero(~obj),256)]
    return tuple(v[take] for v in (x,alt,bounce,halo,yuv(direct),yuv(reflected),yuv(reflected+halo),obj,shadow,occluding))

def dataset(start,count):
    return tuple(np.concatenate(v) for v in zip(*(render(i) for i in range(start,start+count))))

def variants(data,stage):
    x,alt,b,h,y,r,f,*_=data
    z=np.zeros_like(b)
    return [(np.c_[x,z,z],y),(np.c_[x,b,z],r),(np.c_[x,b,h],f)][:stage]

def pred(x):
    return base(x[:,:25])+net.predict(x*2).reshape(-1,3)/20

def mae(p,y):
    return abs(p-y).mean(1)*255

if __name__=='__main__':
    train=dataset(100,36)
    val=dataset(200,12)
    net=MLPRegressor(hidden_layer_sizes=(48,32),random_state=17,batch_size=512,learning_rate_init=.0015)
    for stage in [1,2,3]:
        x,y=[np.vstack(a) for a in zip(*variants(train,stage))]
        target=20*(y-base(x[:,:25]))
        history=[]
        for epoch in range(100):
            net.partial_fit(x*2,target)
            history.append([mae(pred(u),v)[m].mean() for u,v in variants(val,stage)
                            for m in [val[7],~val[7],val[7]&val[8]]])
            last=np.array(history[-6:])
            if epoch>=19 and last.max()<8 and np.ptp(last,axis=0).max()<.65: break
        else: raise RuntimeError(last)
        print('gate',stage,epoch+1,last.max(),np.ptp(last,axis=0).max())
    np.savez('multi.npz',**{f'w{i}':v for i,v in enumerate(net.coefs_)},**{f'b{i}':v for i,v in enumerate(net.intercepts_)})
    test=dataset(300,24)
    x,alt,b,h,y,r,f,obj,shadow,overlap=test
    direct,bounced,full=[pred(u) for u,v in variants(test,3)]
    blind=pred(np.c_[alt,b,h])
    for name,m in [('objects',obj),('background',~obj),('overlap front',overlap),('cross shadow',obj&shadow),('bloom',h.max(1)>.01)]:
        print(name,m.sum(),'base/direct, corrected/direct, full, no cross shadow, no bounce, no bloom',
            np.round([mae(u,v)[m].mean() for u,v in [(base(x),y),(direct,y),(full,f),(blind,f),(pred(np.c_[x,0*b,h]),f),(bounced,f)]],3))
    print('object full p95',np.percentile(255*abs(full[obj]-f[obj]),95))
