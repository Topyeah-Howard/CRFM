"""Shared MLP with randomized visible history, replay and validation-only gates."""
from study import *
from sklearn.neural_network import MLPRegressor


def limit_history(a,i):
    z = np.zeros((len(a),a.shape[1]+len(windows)))
    z[:,:a.shape[1]] = a
    for j in range(len(windows)):
        keep = i>=j
        z[:,a.shape[1]+j] = keep
        z[:,5+j*21:5+(j+1)*21] *= np.asarray(keep).reshape(-1,1)
    return z


def main():
    train = build(plan(317,6,1200))
    val = build(plan(4800,3,300))
    test = build(plan(9200,4,600))
    x,y,_,k = train
    # Fixed physical scales. No statistics from future curriculum stages.
    scale = np.tile([40,40,1,.5,.5],1)
    sx = np.r_[scale,np.tile(np.r_[np.tile(scale,4),1],7)]
    sy = np.array([5,5,.25,.5,.6])
    rng = np.random.default_rng(2026)
    net = MLPRegressor(hidden_layer_sizes=(96,48),random_state=317,
                       learning_rate_init=.001,batch_size=128)
    def predict(a,i):
        return net.predict(limit_history(a/sx,i))*sy
    with open('neural.csv','w') as f:
        writer = csv.writer(f)
        writer.writerow(['stage','frames','group','N','EPE','Y_MAE','normal_deg','albedo_MAE'])
        for level in (1,2,4,8,26):
            idx = np.flatnonzero(k==level)
            old = np.flatnonzero(k<level)
            check = val[3]==level
            history = []
            for epoch in range(1,151):
                size = max(3000,len(idx))
                ids = np.r_[rng.choice(idx,size),rng.choice(old,size//2)]
                rng.shuffle(ids)
                net.partial_fit(limit_history(x[ids]/sx,rng.integers(7,size=len(ids))),y[ids]/sy)
                loss = np.mean([np.abs((predict(val[0][check],j)-val[1][check])/sy).mean()
                                for j in (0,3,6)])
                history.append(loss)
                if epoch>=25 and np.ptp(history[-8:])<.04*np.mean(history[-8:]):
                    break
            else:
                print('unstable',level,flush=True)
                break
            print('level, epochs, validation loss',level,epoch,loss,flush=True)
            a,b,labels,l = test
            for j,n in enumerate(windows):
                err = metrics(predict(a,j)-b)
                for group in (0,1,2,4,8,26,'mixed'):
                    mask = l>=4 if group=='mixed' else l==group
                    writer.writerow([level,n,group,mask.sum(),*err[mask].mean(0)])
                if level==26:
                    print(n,err[l>=4].mean(0),flush=True)
                    if n==3600:
                        with open('per_case.csv','w') as h:
                            sub = csv.writer(h)
                            sub.writerow(['condition','N','EPE','Y_MAE','normal_deg','albedo_MAE'])
                            for label in np.unique(labels):
                                mask = labels==label
                                sub.writerow([label,mask.sum(),*err[mask].mean(0)])
            f.flush()
            np.savez('mlp.npz',sx=sx,sy=sy,level=level,
                     **{f'w{i}':v for i,v in enumerate(net.coefs_)},
                     **{f'b{i}':v for i,v in enumerate(net.intercepts_)})


if __name__=='__main__':
    main()
