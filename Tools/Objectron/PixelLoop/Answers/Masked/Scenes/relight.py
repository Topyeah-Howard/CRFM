"""Learn YUV from separated irradiance features without target pixels."""
import numpy as np
from multi import dataset,mae
from compare import solve
from sklearn.neural_network import MLPRegressor

def features(x,b,h):
    terms=[x[:,:3],x[:,4:5],x[:,5:8],b,h]
    for k in (11,18):
        light=x[:,k:k+3]*x[:,k+3:k+4]*x[:,k+4:k+5]
        d=x[:,k+5:k+6]
        terms.extend([light*d,light*x[:,3:4]*x[:,k+6:k+7]*(d>0)])
    return np.hstack(terms)

def pack(d):
    x,_,b,h,y,r,f,*_=d
    return np.vstack([features(x,b*0,h*0),features(x,b,h*0),features(x,b,h)]),np.vstack([y,r,f])

if __name__=='__main__':
    x,y=pack(dataset(100,36))
    v,z=pack(dataset(200,12))
    mu=x.mean(0)
    sd=x.std(0).clip(.045)
    net=MLPRegressor(hidden_layer_sizes=(64,48),random_state=19,batch_size=512,learning_rate_init=.002)
    best=np.inf
    for epoch in range(45):
        net.partial_fit((x-mu)/sd,3*y)
        error=mae(net.predict((v-mu)/sd)/3,z).mean()
        if epoch%5==4: print(epoch+1,error,flush=True)
        if error<best:
            best=error
            np.savez('relight.npz',mu=mu,sd=sd,epoch=epoch+1,**{f'w{i}':a for i,a in enumerate(net.coefs_)},**{f'b{i}':a for i,a in enumerate(net.intercepts_)})
