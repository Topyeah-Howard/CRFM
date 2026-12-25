"""Paired material vs surface-normal interventions at a fixed point."""
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def generate(seed,size):
    rng = np.random.default_rng(seed)
    slope = rng.uniform(-.6,.6,(size,2))
    n = np.c_[slope,np.ones(size)]
    return n/np.linalg.norm(n,axis=1,keepdims=True),rng.uniform(.12,.95,(size,3))


def answers(n,albedo,mode):
    # Three known directional sources, matte linear RGB. No shadows or saturation.
    theta = 2*np.pi*np.arange(3)/3
    lights = np.c_[.6*np.cos(theta),.6*np.sin(theta),np.full(3,.8)]
    gains = .1+.85*np.maximum(0,n@lights.T)
    if mode=='white':
        return albedo*gains[:,:1]
    if mode=='mixed':
        return albedo*gains
    if mode=='three-white':
        return (albedo[:,None,:]*gains[:,:,None]).reshape(len(n),9)
    return np.hstack([albedo*np.roll(gains,k,axis=1) for k in range(3)])


def angle(a,b):
    return np.degrees(np.arccos(np.clip(np.sum(a*b,axis=1)/
        np.maximum(1e-9,np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)),-1,1)))


if __name__=='__main__':
    n,r = generate(317,24000)
    a,b = generate(318,5000)
    c,d = generate(319,5000)
    print('front-facing constant normal MAE',angle(a,np.array([[0,0,1.]])).mean())
    for mode in ('white','mixed','three-white','cyclic'):
        model = make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(48,32),
            random_state=317,early_stopping=True,max_iter=150,learning_rate_init=.002))
        model.fit(answers(n,r,mode),np.c_[n,r])
        def predict(normal,color):
            return model.predict(answers(normal,color,mode))
        y = predict(a,b)
        recolor = predict(a,d)
        tilt = predict(c,b)
        print(mode,'angle, albedo MAE, normal drift after recolor, albedo drift after tilt',
              np.round([angle(y[:,:3],a).mean(),abs(y[:,3:]-b).mean(),
                        angle(y[:,:3],recolor[:,:3]).mean(),abs(y[:,3:]-tilt[:,3:]).mean()],5))
