import numpy as np
from sklearn.tree import DecisionTreeRegressor
groups=['shadow','reflection','halo','gloss','noise1','noise2']
def data(seed,missing):
    a=np.load(str(seed)+'.npy').reshape(-1,36)
    p=a[:,:3]
    e=a[:,4:5]
    rgb=p*a[:,5:8]
    for j in [11,18]:
        light=a[:,j:j+3]*a[:,j+3:j+4]
        vis=a[:,j+4:j+5] if 'shadow' not in missing else 1
        d=a[:,j+5:j+6]
        spec=0 if 'gloss' in missing else .28*a[:,3:4]*a[:,j+6:j+7]*(d>0)
        rgb+=vis*light*(p*d+spec)
    if 'reflection' not in missing: rgb+=p*a[:,25:28]
    signal=rgb*e
    if 'halo' not in missing: signal+=a[:,28:31]
    r,g,b=signal.clip(0,1).T**(1/2.2)
    y=.299*r+.587*g+.114*b
    pred=np.c_[y,.492*(b-y),.877*(r-y)]
    rng=np.random.default_rng(seed)
    controls=[a[:,[15,22]],a[:,25:28],a[:,28:31],a[:,3:4],rng.random((len(a),2)),rng.random((len(a),3))]
    return controls,255*(a[:,31:34]-pred)
def run(missing):
    datasets=[data(s,missing) for s in [610,611,612,502]]
    def loss(r): return abs(r).mean()
    base=np.array([loss(r) for x,r in datasets])
    scores=[]
    for k in range(len(groups)):
        x,r=datasets[0]
        model=DecisionTreeRegressor(max_depth=5,min_samples_leaf=64,random_state=7).fit(x[k],r)
        scores.append([loss(r-model.predict(x[k])) for x,r in datasets])
    gain=base-np.array(scores)
    valid=gain[:,1:3].min(1)
    k=valid.argmax()
    chosen=valid[k]>.02
    print('+'.join(missing) or 'complete',groups[k] if chosen else 'none','val gain',round(valid[k],4),
          'test MAE before after',round(base[3],4),round(scores[k][3] if chosen else base[3],4))
if __name__=="__main__":
    for key in groups[:4]: run([key])
    run(['shadow','reflection','halo'])
    run([])
