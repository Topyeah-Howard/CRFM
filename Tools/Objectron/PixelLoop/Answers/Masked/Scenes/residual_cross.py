from residual_synth import groups,np
from sklearn.ensemble import ExtraTreesRegressor

def sample(a,missing):
    p=a[:,:3]
    e=a[:,4:5]
    rgb=p*a[:,5:8]
    incident=[]
    shine=[]
    for j in [11,18]:
        light=a[:,j:j+3]*a[:,j+3:j+4]
        vis=a[:,j+4:j+5] if 'shadow' not in missing else 1
        d=a[:,j+5:j+6]
        half=a[:,j+6:j+7]*(d>0)
        spec=0 if 'gloss' in missing else .28*a[:,3:4]*half
        rgb+=vis*light*(p*d+spec)
        incident.append(e*light*(p*d+spec))
        shine.append(e*vis*light*half)
    if 'reflection' not in missing: rgb+=p*a[:,25:28]
    signal=rgb*e
    if 'halo' not in missing: signal+=a[:,28:31]
    pred=signal.clip(0,1)**(1/2.2)
    y,u,v=a[:,31:34].T
    r=y+v/.877
    b=y+u/.492
    truth=np.c_[r,(y-.299*r-.114*b)/.587,b]
    def flat(x): return np.broadcast_to(x,p.shape).ravel()
    rng=np.random.default_rng(len(a))
    controls=[np.c_[flat(a[:,15:16]),flat(a[:,22:23]),flat(incident[0]),flat(incident[1])],
              np.c_[flat(a[:,25:28]),flat(e*p)],flat(a[:,28:31])[:,None],
              np.c_[flat(a[:,3:4]),flat(sum(shine))],
              rng.random((p.size,2)),rng.random((p.size,3))]
    return [np.c_[flat(signal),x] for x in controls],(truth-pred).ravel(),pred

def mae(diff):
    r,g,b=diff.reshape(-1,3).T
    y=.299*r+.587*g+.114*b
    return abs(np.c_[y,.492*(b-y),.877*(r-y)]).mean()*255

datasets=[np.load(str(s)+'.npy').reshape(-1,36) for s in (610,611,612,502)]
def run(missing):
    samples=[sample(a,missing) for a in datasets]
    base=np.array([mae(r) for x,r,p in samples])
    scores=[]
    for k in range(len(groups)):
        x,r,p=samples[0]
        model=ExtraTreesRegressor(n_estimators=8,max_depth=12,min_samples_leaf=12,random_state=71).fit(x[k],r)
        scores.append([mae(r-model.predict(x[k])) for x,r,p in samples[1:3]])
    valid=(base[1:3]-np.array(scores)).min(1)
    k=valid.argmax()
    after=base[3]
    if valid[k]>.02:
        x,r,p=samples[0]
        model=ExtraTreesRegressor(n_estimators=8,max_depth=12,min_samples_leaf=12,random_state=71).fit(x[k],r)
        x,r,p=samples[3]
        after=mae(r-model.predict(x[k]))
    print('+'.join(missing) or 'complete',groups[k] if valid[k]>.02 else 'none',valid.round(3),'test',round(base[3],4),round(after,4),flush=True)
if __name__=="__main__":
    for key in groups[:4]: run([key])
    run(['shadow','reflection','halo'])
    run([])
