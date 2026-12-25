import numpy as np
from sklearn.neural_network import MLPRegressor
from relight import features

def channels(x,b,h):
    a=features(x,b,h)
    return np.stack([a[:,:3],np.repeat(a[:,3:4],3,axis=1),a[:,4:7],a[:,7:10],a[:,10:13],
                     a[:,13:16]+a[:,19:22],a[:,16:19]+a[:,22:25]],axis=-1).reshape(-1,7)

def train():
    from multi import yuv
    rng=np.random.default_rng(901)
    x=rng.random((40000,25))
    x[:,4]=.78+.57*x[:,4]
    x[:,5:8]=.07+.18*x[:,5:8]
    for j in [11,18]:
        x[:,j:j+3]=.52+.48*x[:,j:j+3]
        x[:,j+3]=.55+.95*x[:,j+3]
        x[:,j+4]=rng.choice([0,1/3,2/3,1],len(x))
        x[:,j+6]**=10
        x[rng.random(len(x))<.4,j+5]=0
    b=rng.random((len(x),3))**3*.36
    h=rng.random(b.shape)**4*.32
    a=channels(x,b,h)
    pigment,exp,ambient,bounce,halo,d,s=a.T
    target=((pigment*(ambient+bounce+d)+.28*s)*exp+halo).clip(0,1)**(1/2.2)
    net=MLPRegressor(hidden_layer_sizes=(32,24),batch_size=512,random_state=3,learning_rate_init=.003)
    for i in range(28):
        net.partial_fit(a,3*target)
    np.savez('shared.npz',**{f'w{i}':v for i,v in enumerate(net.coefs_)},**{f'b{i}':v for i,v in enumerate(net.intercepts_)})

def predict(x,b,h):
    a=channels(x,b,h)
    for i in range(3):
        a=a@w[f'w{i}']+w[f'b{i}']
        if i<2: a=a.clip(0)
    r,g,blue=(a.reshape(-1,3)/3).clip(0,1).T
    y=.299*r+.587*g+.114*blue
    return np.c_[y,.492*(blue-y),.877*(r-y)]

if __name__=='__main__':
    import audit_shared as check
    train()
    w=np.load('shared.npz')
    check.predict=predict
    check.run()
