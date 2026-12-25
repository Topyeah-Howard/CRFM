"""Local material response on cached Level 7 object samples."""
import numpy as np
import shared,base64,io
from sklearn.neural_network import MLPRegressor
from multi import yuv

def inputs(data,kind,seed):
    rng=np.random.default_rng(seed)
    x=data[:,:25]
    n=x[:,8:11]
    eye=np.array([0,.34,.94])
    eye/=np.linalg.norm(eye)
    c=(n@eye).clip(0,1)[:,None]
    u=rng.random((len(data),6))
    if seed>=500: u[:]=np.tile(u[:512],(len(data)//512,1))
    metal,trans,rough,scatter=[u[:,i:i+1] for i in range(4)]
    if kind==0:
        metal[:]=1
        trans[:]=0
        rough*=.6
    if kind==1:
        metal[:]=0
        trans[:]=1
        rough*=.05
        scatter[:]=0
    if kind==2:
        metal[:]=0
        trans[:]=.55+.45*trans
        scatter[:]=.4+.6*scatter
    eta=1.3+.55*u[:,4:5]
    thickness=.1+1.4*u[:,5:6]
    ct=np.sqrt(1-(1-c*c)/eta**2)
    refr=-eye/eta+(c/eta-ct)*n
    refl=2*c*n-eye
    phase=rng.uniform(0,6.28,3)
    def env(d):
        return .48+.24*np.sin(7*d+phase)+.2*np.cos(15*d[:,::-1]+phase)
    pigment=x[:,:3]
    f0=metal*pigment+(1-metal)*((eta-1)/(eta+1))**2
    fr=f0+(1-f0)*(1-c)**5
    through=(1-fr)*(1-metal)*trans*np.exp(-(1-pigment)*thickness/ct)
    diffuse=(1-fr)*(1-metal)*(1-trans)*pigment
    radiance=x[:,5:8]+data[:,25:28]
    spec=np.zeros_like(radiance)
    for k in [11,18]:
        light=x[:,k:k+3]*x[:,k+3:k+4]*x[:,k+4:k+5]
        radiance+=light*x[:,k+5:k+6]
        spec+=light*x[:,k+6:k+7]*(x[:,k+5:k+6]>0)
    reflected=(1-rough)*(env(refl)+spec)+rough*.48
    transmitted=(1-scatter)*env(refr)+scatter*.48
    a=np.stack([diffuse,radiance,fr,reflected,through,transmitted,
                np.broadcast_to(x[:,4:5],fr.shape),data[:,28:31]],axis=-1)
    straight=a.copy()
    straight[:,:,5]=(1-scatter)*env(np.broadcast_to(-eye,n.shape))+scatter*.48
    d,l,f,r,t,b,e,h=a.transpose(2,0,1)
    target=((d*l+f*r+t*b)*e+h).clip(0,1)
    return a,target,straight

def convert(rgb):
    r,g,b=rgb.T
    y=.299*r+.587*g+.114*b
    return np.c_[y,.492*(b-y),.877*(r-y)]

def encode(a):
    z=a.copy()
    for k in (0,2,4):
        z[:,:,k+1]*=(z[:,:,k]>0)
    return z.reshape(-1,8)

def predict(a):
    return convert((net.predict(encode(a))/3).clip(0,1).reshape(-1,3))

def err(p,y):
    return abs(p-y).mean(1)*255

def points(seed):
    d=np.load(str(seed)+'.npy')
    return d[d[:,:,34]>0,:31]

if __name__=='__main__':
    train,val,test=points(610),points(611),points(502)
    net=MLPRegressor(hidden_layer_sizes=(40,24),batch_size=512,learning_rate_init=.002,random_state=90)
    batches=[]
    checks=[]
    for i in range(4):
        a,t,_=map(np.vstack,zip(*(inputs(train[j::3],i,100+i+j*10) for j in range(3))))
        batches.append((encode(a),3*t.ravel()**(1/2.2)))
        v,z,_=inputs(val[::4],i,200+i)
        checks.append((v,yuv(z)))
        x,y=map(np.concatenate,zip(*batches))
        hist=[]
        for epoch in range(75):
            net.partial_fit(x,y)
            hist.append([err(predict(q),r).mean() for q,r in checks])
            last=np.array(hist[-6:])
            if epoch>=14 and last.max()<8 and np.ptp(last,axis=0).max()<.65: break
        else: raise RuntimeError(last)
        print('gate',i,epoch+1,last.max(),np.ptp(last,axis=0).max())
    np.savez('material.npz',**{f'w{i}':v for i,v in enumerate(net.coefs_)},**{f'b{i}':v for i,v in enumerate(net.intercepts_)})
    shared.w=np.load(io.BytesIO(base64.b64decode(open('shared.b64','rb').read())))
    for seed in [502,612]:
        data=points(seed)
        old=shared.predict(data[:,:25],data[:,25:28],data[:,28:31])
        for i in range(4):
            a,t,s=inputs(data,i,seed+i)
            truth=yuv(t)
            e=err(predict(a),truth)
            print(seed,i,'old new peak straight',np.round([err(old,truth).mean(),e.mean(),e.reshape(-1,512).mean(1).max(),err(predict(s),truth).mean()],4))
