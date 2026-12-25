"""Cross-fit a real-data reliability check. Each evaluation clip is excluded."""
from sklearn.ensemble import ExtraTreesRegressor
import numpy as np
names=['47','28','39','new31','new4','new12']
def features(a):
    return np.c_[a[:,5:14],np.linalg.norm(a[:,3:5],axis=1),a[:,6]-a[:,8]]
def error(a):
    return np.stack([np.linalg.norm(a[:,3:5]+s*a[:,14:16]*a[:,16:17]-a[:,-2:],axis=1)
                     for s in [0,.25,.5,1]],axis=1)
if __name__=='__main__':
    data=[np.load(n+'-tracks.npy') for n in names]
    pooled=[]
    for i,(name,test) in enumerate(zip(names,data)):
        train=np.vstack(data[:i]+data[i+1:])
        train=train[train[:,16]>0]
        e=error(train)
        model=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=80,random_state=51)
        model.fit(features(train),e[:,:1]-e[:,1:])
        gain=model.predict(features(test))
        chosen=np.argmax(np.c_[np.zeros(len(test)),gain],axis=1)
        errors=error(test)
        out=np.c_[errors[:,0],errors[np.arange(len(test)),chosen]]
        pooled.append(out)
        print(name,len(out),np.sum((chosen>0)&(test[:,16]>0)),out.mean(0),np.percentile(out,95,axis=0))
    out=np.vstack(pooled)
    print('pooled',out.mean(0),np.percentile(out,95,axis=0))
