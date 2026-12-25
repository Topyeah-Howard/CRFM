"""Four continuous minutes plus 0.5 s for labels. No repeated clips."""
from net import limit_history
from study import *


def mlp(x,w,j):
    h = limit_history(x/w['sx'],j)
    for i in range(2):
        h = np.maximum(0,h@w[f'w{i}']+w[f'b{i}'])
    return (h@w['w2']+w['b2'])*w['sy']


def evaluate():
    with np.load('mlp.npz') as a:
        model = dict(a)
    print('stage',model['level'])
    rng = np.random.default_rng(9001)
    rows = rng.uniform(-1,1,(96,D))
    ids = np.arange(900000,900096)
    out = []
    for i in range(0,len(rows),12):
        visible,clean,theta,pig = simulate(rows[i:i+12],ids[i:i+12],True)
        for t in range(3599,7200,150):
            ok = np.isfinite(visible[:,t,0])
            if not ok.any():
                continue
            features = extract(visible[ok,t-3599:t+1])
            target = np.c_[clean[ok,t+15,:3]-clean[ok,t,:3],theta[ok,t],pig[ok]]
            for j,n in enumerate(windows):
                err = metrics(mlp(features,model,j)-target)
                for key,e in zip(ids[i:i+12][ok],err):
                    out.append([key,t,n,*e])
    x = np.array(out)
    # Resample whole sequences, keeping all paired anchors together.
    with open('rolling.csv','w') as f:
        writer = csv.writer(f)
        writer.writerow(['frames','anchors','EPE','Y_MAE','normal_deg','albedo_MAE'])
        for n in windows:
            sub = x[x[:,2]==n,3:]
            writer.writerow([n,len(sub),*sub.mean(0)])
            print(n,len(sub),sub.mean(0))
    def by_track(n):
        return np.array([x[(x[:,0]==key)&(x[:,2]==n),3:].mean(0) for key in ids])
    delta = by_track(3600)-by_track(30)
    boot = delta[rng.integers(len(ids),size=(2000,len(ids)))].mean(1)
    print('equal-track delta 120s minus 1s',delta.mean(0))
    print('95% bootstrap',np.percentile(boot,[2.5,97.5],axis=0))


if __name__=='__main__':
    evaluate()
