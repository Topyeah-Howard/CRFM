import numpy as np,io,base64
from scipy.ndimage import uniform_filter
import material as m,camera as c
def load(name):
    return np.load(io.BytesIO(base64.b64decode(open(name+'.b64','rb').read())))
c.w=load('camera')
w=load('material')
def predict(a):
    z=m.encode(a)
    for i in range(3):
        z=z@w[f'w{i}']+w[f'b{i}']
        if i<2:z=z.clip(0)
    return (z.reshape(-1,3)/3).clip(0,1)**2.2

def sensor(r,gain,wb):
    r=r.reshape(24,32,3)
    near=(uniform_filter(r,(3,3,1))*9-r)/8
    return np.stack([r,near,np.full_like(r,gain),np.broadcast_to(wb,r.shape)],-1)

def render(a):
    return (((a[...,0]+16*a[...,1])/17*a[...,2]*a[...,3]).clip(0,1))**(1/2.2)

def run(seed,t):
    y,x=np.mgrid[-12:12,-16:16]/16
    d=np.zeros((24,32,31))
    d[:,:,:3]=.45+.25*np.sin(13*x[...,None]+np.arange(3)+seed)
    d[:,:,4]=1
    d[:,:,5:8]=.14
    n=np.stack([x,y,np.ones_like(x)],2)
    n/=np.linalg.norm(n,axis=2,keepdims=True)
    d[:,:,8:11]=n
    for k,sign in [(11,1),(18,-1)]:
        angle=.19*t+sign*1.2
        ray=np.array([np.cos(angle),.4,np.sin(angle)])/np.sqrt(1.16)
        d[:,:,k:k+3]=[1,.86,.73] if sign==1 else [.68,.85,1]
        d[:,:,k+3]=.8
        d[:,:,k+4]=np.clip(6*(sign*x+.4*np.sin(angle)+.3),0,1)
        d[:,:,k+5]=(n@ray).clip(0)
        h=ray+[0,.34,.94]
        d[:,:,k+6]=(n@(h/np.linalg.norm(h))).clip(0)**20
    a=np.empty((24,32,3,8))
    truth=np.empty((24,32,3))
    for i in range(4):
        # fixed local material parameters across time
        q=d[:,8*i:8*i+8].reshape(-1,31)
        u,v,_=m.inputs(q,i,seed+i)
        a[:,8*i:8*i+8]=u.reshape(24,8,3,8)
        truth[:,8*i:8*i+8]=v.reshape(24,8,3)
    gain=1+.32*np.sin(.24*t)
    wb=np.array([1+.2*np.cos(.21*t),1,1-.2*np.cos(.21*t)])
    ref=sensor(truth,gain,wb)
    est=sensor(predict(a.reshape(-1,3,8)),gain,wb)
    fixed=est.copy()
    fixed[...,2:]=1
    # Estimate only the product of exposure and WB using separate calibration sites.
    obs=render(ref)
    cal=np.zeros((24,32),bool)
    cal[1::4,1::4]=True
    ratio=obs[cal]**2.2/np.maximum(render(fixed)[cal]**2.2,.01)
    fitted=fixed.copy()
    fitted[...,3]=np.median(ratio,axis=0).clip(.5,1.8)
    arr=c.yuv(np.stack([obs,c.predict(fixed),c.predict(fitted),c.predict(est)]))
    return abs(arr[1:,~cal]-arr[0,~cal]).mean((1,2))*255
for seed in [76,86,96]:
    rows=np.array([run(seed,t) for t in range(121)])
    print(seed,'fixed fitted known',rows.mean(0),rows.max(0))
