from scenes import *
from sklearn.neural_network import MLPRegressor

def dataset(name,split):
    return tuple(np.concatenate(a) for a in zip(*(sample(name,10000*names.index(name)+100*split+i,512)
        for i in range([8,3,4][split]))))

def score(d):
    x,y,noisy,obj=d
    pred=net.predict(2*x-1)/3
    err=255*abs(pred-y)
    return [err[obj].mean(),err[~obj].mean(),255*abs(pred[obj]-noisy[obj]).mean(),np.percentile(err[obj],95)]

if __name__=='__main__':
    net=MLPRegressor(hidden_layer_sizes=(64,48),batch_size=256,random_state=7,learning_rate_init=.002)
    train,val={},{}
    for stage,group in enumerate(levels):
        for name in group:
            train[name]=dataset(name,0)[:2]
            val[name]=dataset(name,1)
        x,y=[np.vstack(a) for a in zip(*train.values())]
        history=[]
        for epoch in range(100):
            net.partial_fit(2*x-1,3*y)
            history.append([score(d)[0] for d in val.values()])
            last=np.array(history[-6:])
            if epoch>=19 and last.max()<8 and np.ptp(last,axis=0).max()<.65:
                break
        else:
            raise RuntimeError((stage,last))
        print(stage,group,epoch+1,'max val, max span',last.max(),np.ptp(last,axis=0).max())
    np.savez('model.npz',**{f'w{i}':v for i,v in enumerate(net.coefs_)},**{f'b{i}':v for i,v in enumerate(net.intercepts_)})
    print('class, object, surroundings, noisy object, object p95')
    for name in names:
        print(name,np.round(score(dataset(name,2)),3))
