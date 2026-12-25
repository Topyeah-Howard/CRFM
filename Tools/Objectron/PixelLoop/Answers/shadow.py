"""Cast-shadow curriculum on analytical surface samples, independent of E10."""
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_recall_fscore_support


def scene(seed, level):
    r = np.random.default_rng(seed)
    u = r.uniform
    p = np.c_[u(-2,2,(400,2)),np.zeros(400)]
    blocker = np.r_[u(-.65,.65,2),u(.8,1.5)]
    velocity = np.r_[u(-.25,.25,2),0]
    radius = u(.32,.65)
    lamps = u([-1.8,-1.8,3.4],[1.8,1.8,5],(2,3))
    speeds = np.c_[u(-.28,.28,(2,2)),np.zeros(2)]
    colors = np.array([[1,.88,.78],[.48,.72,1.]])
    # Material boundaries independent of the geometric shadow.
    rgb = u(.45,.96,3)*np.ones_like(p)
    dark = np.sin(p[:,0]*u(3,12)+p[:,1]*u(2,7))>0
    if level>=2:
        rgb[dark] *= u(.12,.42)
        rgb *= u(.85,1,(len(p),1))
    exposure_rate = u(-.15,.15)
    history = []
    for t in (-3,-2,-1,0):
        center = blocker + t*velocity
        lit = np.full_like(p,.14)
        direct = np.zeros_like(p)
        lost = np.zeros_like(p)
        for j in range(1 + int(level>=4)):
            lamp = lamps[j]+(speeds[j]*t if level>=3 else 0)
            ray = lamp-p
            d2 = (ray*ray).sum(1)
            k = np.clip(((center-p)*ray).sum(1)/d2,0,1)
            hit = np.linalg.norm(p+k[:,None]*ray-center,axis=1)<radius
            energy = colors[j]*((lamp[2]/np.sqrt(d2))/(1+.035*d2))[:,None]
            direct += energy
            lost += energy*hit[:,None]
        lit += direct-lost
        exposure = 1+exposure_rate*(t+1) if level>=3 else 1
        color = np.clip(rgb*lit*exposure,0,1)
        y = color @ [.299,.587,.114]
        history.append(np.c_[y,.492*(color[:,2]-y),.877*(color[:,0]-y)])
    # Fraction of direct luminance blocked, before material and clipping.
    luma = np.array([.299,.587,.114])
    shadow = (lost@luma)/(direct@luma)
    h = np.stack(history,axis=1)
    # Only measured point histories and their differences reach the classifier.
    x = np.c_[h.reshape(len(p),-1),np.diff(h,axis=1).reshape(len(p),-1)]*4
    return np.c_[x,shadow,dark]


def data(start,n,level):
    return np.vstack([scene(seed,level) for seed in range(start,start+n)])


def metrics(net,rows):
    score = net.predict_proba(rows[:,:-2])[:,1]
    pred = score>=.5
    s = rows[:,-2]
    truth = s>1e-6
    p,r,f,_ = precision_recall_fscore_support(truth,pred,average='binary',zero_division=0)
    dark = ~truth & (rows[:,-1]>0)
    partial = truth & (s<.999999)
    return np.array([p,r,f,pred[~truth].mean(),
                     pred[dark].mean() if dark.any() else np.nan,
                     pred[partial].mean() if partial.any() else np.nan])


if __name__=='__main__':
    rng = np.random.default_rng(317)
    net = MLPClassifier(hidden_layer_sizes=(32,16),activation='tanh',random_state=317,
                        batch_size=512,learning_rate_init=.002)
    replay = []
    for level in range(1,5):
        rows = data(0,80,level)
        val = data(10000,24,level)
        history = []
        for epoch in range(1,81):
            batch = rows
            if replay:
                pool = np.vstack(replay)
                batch = np.vstack([rows,pool[rng.integers(len(pool),size=len(rows)//2)]])
            rng.shuffle(batch)
            net.partial_fit(batch[:,:-2],batch[:,-2]>1e-6,classes=[False,True])
            history.append(metrics(net,val)[2:4])
            if epoch>=15 and (np.ptp(history[-5:],axis=0)<[.012,.006]).all():
                break
        else:
            raise RuntimeError(f'unstable level {level}')
        print('level epochs validation-F1 FPR',level,epoch,*history[-1],flush=True)
        replay.append(rows)
    np.savez('shadow.npz',**{f'w{i}':v for i,v in enumerate(net.coefs_)},
             **{f'b{i}':v for i,v in enumerate(net.intercepts_)})
    print('level positives precision recall F1 FPR dark-FPR partial-recall')
    for level in range(1,5):
        test = data(20000,40,level)
        m = metrics(net,test)
        if level==1:
            m[4] = np.nan
        print(level,(test[:,-2]>1e-6).sum(),*np.round(m,5))
