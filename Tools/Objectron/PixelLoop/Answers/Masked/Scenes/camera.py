"""Level 9 camera response on known multilayer surface conditions."""
import numpy as np
from sklearn.neural_network import MLPRegressor
import subprocess as sp

def frame(seed,t,mode):
    rng=np.random.default_rng(seed)
    y,x=np.mgrid[-24:24,-32:32]
    t=t+.3*seed
    active=lambda i: mode==i or mode==6
    f=52+14*np.sin(.31*t) if active(0) else 52
    k=.24*np.sin(.27*t) if active(1) else 0
    u=x/f
    v=y/f
    scale=1+k*(u*u+v*v)
    u,v=u*scale,v*scale
    aperture=.17 if active(2) else 0
    focus=2.4+1.1*np.cos(.38*t)
    travel=.15*np.sin(.6*t) if active(3) else 0
    colors=rng.uniform(.12,.9,(3,3))
    phase=rng.uniform(0,6,3)
    def ray(a,b,s):
        rgb=np.zeros((48,64,3))
        for i,z in enumerate([5.,2.6,1.45]):
            X=z*u+.24*np.sin(.3*t)+travel*s+aperture*a*(1-z/focus)
            Y=z*v+aperture*b*(1-z/focus)
            if i==0: mask=np.ones(x.shape,bool)
            elif i==1: mask=(abs(X-.46)<.57)&(abs(Y)<.78)
            else: mask=(X+.32)**2+(Y-.06)**2<.32**2
            tex=.73+.17*np.sin(15*X+phase[i])+.1*np.cos(31*Y)
            light=.52+.32*np.cos(2*X+.42*t)+.22*np.cos(3*Y-.3*t)
            light*=np.where((X+.36*Y)>.35*np.sin(t*.2),1,.46)
            rgb[mask]=(tex*light)[mask,None]*colors[i]
        return rgb
    center=ray(0,0,0)
    if aperture or travel:
        near=np.mean([ray(np.cos(i*np.pi/4),np.sin(i*np.pi/4),s)
                      for i in range(8) for s in [-1,1]],axis=0)
    else: near=center
    exposure=np.clip(.22/center.mean(),.65,2.2) if active(4) else 1
    means=center.mean((0,1))
    wb=np.clip(means.mean()/means,.6,1.6) if active(5) else np.ones(3)
    inputs=np.stack([center,near,np.full_like(center,exposure),np.broadcast_to(wb,center.shape)],-1)
    signal=((center+16*near)/17*exposure*wb).clip(0,1)
    return inputs,signal**(1/2.2)

def sample(seed,mode):
    rng=np.random.default_rng(seed+mode)
    rows=[]
    for t in range(0,120,6):
        a,y=frame(seed,t,mode)
        idx=rng.choice(y.size,384,replace=False)
        rows.append(np.c_[a.reshape(-1,4)[idx],y.ravel()[idx]])
    return np.vstack(rows)

def yuv(a):
    r,g,b=a.transpose(3,0,1,2)
    y=.299*r+.587*g+.114*b
    return np.stack([y,.492*(b-y),.877*(r-y)],-1)

def codec(a):
    cmd=['ffmpeg','-loglevel','error','-threads','1']
    stream=sp.check_output(cmd+['-f','rawvideo','-pix_fmt','rgb24','-s','64x48','-r','1','-i','-','-c:v','libx264','-threads','1','-crf','25','-pix_fmt','yuv420p','-f','h264','-'],input=np.rint(a*255).astype('u1').tobytes())
    raw=sp.check_output(cmd+['-f','h264','-i','-','-f','rawvideo','-pix_fmt','rgb24','-'],input=stream)
    return np.frombuffer(raw,'u1').reshape(a.shape)/255

def predict(a):
    h=a.reshape(-1,4)
    for i in range(3):
        h=h@w[f'w{i}']+w[f'b{i}']
        if i<2: h=h.clip(0)
    return (h/3).clip(0,1).reshape(a.shape[:-1])

def test(seed,mode):
    times=range(121) if mode==6 else range(0,121,10)
    a,y=map(np.stack,zip(*(frame(seed,t,mode) for t in times)))
    pred=yuv(predict(a))
    def report(truth):
        e=255*abs(pred-yuv(truth)).mean((1,2,3))
        return np.round([e.mean(),e.max()],3)
    blind=a.copy()
    blind[...,1]=blind[...,0]
    print(seed,mode,'clean mean peak',report(y),'center only',round(255*abs(yuv(predict(blind))-yuv(y)).mean(),3))
    if mode==6:
        noisy=(y**2.2+np.random.default_rng(seed).normal(size=y.shape)*np.sqrt(.00001+.0002*y**2.2)).clip(0,1)**(1/2.2)
        print('noise',report(noisy),'codec',report(codec(y)),'both',report(codec(noisy)))

if __name__=='__main__':
    net=MLPRegressor(hidden_layer_sizes=(32,24),random_state=41,batch_size=512,learning_rate_init=.003)
    for stage in range(7):
        data=np.vstack([sample(31,i) for i in range(stage+1)])
        checks=[sample(52,i) for i in range(stage+1)]
        hist=[]
        for epoch in range(80):
            net.partial_fit(data[:,:4],3*data[:,4])
            hist.append([255*abs(net.predict(v[:,:4])/3-v[:,4]).mean() for v in checks])
            last=np.array(hist[-6:])
            if epoch>=14 and last.max()<8 and np.ptp(last,axis=0).max()<.65: break
        else: raise RuntimeError(last)
        print('gate',stage,epoch+1,last.max(),np.ptp(last,axis=0).max())
    np.savez('camera.npz',**{f'w{i}':v for i,v in enumerate(net.coefs_)},**{f'b{i}':v for i,v in enumerate(net.intercepts_)})
    w=np.load('camera.npz')
    for i in range(7): test(73,i)
    for seed in [94,115]: test(seed,6)
