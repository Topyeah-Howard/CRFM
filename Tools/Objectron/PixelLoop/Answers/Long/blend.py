import numpy as np
from scipy.optimize import minimize
import csv
from changes import flags, seconds


def split(data):
    return data[:,7:22].reshape(-1,3,5),data[:,-3:]


def fit(data,alpha):
    x,y = split(data)
    def solve(a,b):
        def loss(w):
            return np.linalg.norm(a@w-b,axis=1).mean()+alpha*np.sum(w*w)
        result = minimize(loss,np.ones(5)/5,method='SLSQP',bounds=[(0.,1.)]*5,
                          constraints={'type':'eq','fun':lambda w:w.sum()-1},
                          options={'ftol':1e-9,'maxiter':200})
        if not result.success:
            raise RuntimeError(result.message)
        return result.x
    xy = solve(x[:,:2],y[:,:2])
    lum = solve(x[:,2:]*255,y[:,2:]*255)
    return np.stack([xy,xy,lum])


def errors(data,w):
    x,y = split(data)
    diff = (x*w).sum(2)-y
    return np.c_[np.linalg.norm(diff[:,:2],axis=1),abs(diff[:,2])*255]


def evaluate():
    train,val,test = [np.load(n+'.npy') for n in ('train','valid','test')]
    methods = {'prior':np.eye(5)[[0,0,1]],'long':np.eye(5)[[1,1,1]],
               'velocity':np.eye(5)[[3,3,3]]}
    for level in range(1,6):
        subset = train[train[:,1:6].sum(1)<=level]
        check = val[val[:,1:6].sum(1)<=level]
        options = [fit(subset,a) for a in (0,.01,.1)]
        score = np.array([errors(check,w).mean(0) for w in options])
        i,j = score.argmin(0)
        methods['level'+str(level)] = np.vstack([options[i][:2],options[j][2]])
        print(level,len(subset),score[i,0],score[j,1])
    print('xy, Y weights',methods['level5'][[0,2]])
    np.savetxt('blend.csv',methods['level5'],delimiter=',')
    groups = {'all':np.ones(len(test),bool)}
    for i in range(6):
        groups['count'+str(i)] = test[:,1:6].sum(1)==i
    for bits in np.unique(test[:,1:6],axis=0):
        groups['+'.join(np.array(flags)[bits.astype(bool)]) or 'control'] = (test[:,1:6]==bits).all(1)
    for s in seconds:
        groups['event'+str(s)] = (test[:,6]==round(30*s)) & (test[:,2:4].sum(1)>0)
    with open('comparison.csv','w') as f:
        writer = csv.writer(f)
        writer.writerow(['method','group','N','EPE','Y_MAE','EPE95','Y95'])
        for name,w in methods.items():
            err = errors(test,w)
            for label,mask in groups.items():
                e = err[mask]
                writer.writerow([name,label,len(e),*e.mean(0),*np.percentile(e,95,axis=0)])
            print(name,err.mean(0),np.percentile(err,95,axis=0))
    rng = np.random.default_rng(317)
    delta = errors(test,methods['level5'])-errors(test,methods['prior'])
    for group in ('all','control','count5'):
        d = np.array([delta[groups[group]&(test[:,0]==seed)].mean(0) for seed in np.unique(test[:,0])])
        print(group,'delta',d.mean(0),'95%',np.percentile(d[rng.integers(len(d),size=(3000,len(d)))].mean(1),[2.5,97.5],axis=0))


if __name__=='__main__':
    evaluate()
