"""Per-source shadow attribution for the two lights of spatial.scene."""
import base64
import io
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score
from spatial import scene, classify, angle


def inputs(p, x, foot, radius):
    h = x[:, :12].reshape(-1,4,3)
    chroma = h[:,:,1:]/np.maximum(h[:,:,:1],.01)
    deviation = chroma-np.median(chroma,axis=0)
    near = cKDTree(p).query(p,k=10)[1]
    return np.c_[x, deviation.reshape(len(x),8)*6,
                 deviation[near,-1].mean(1)*6, h[near,-1,0].mean(1),
                 np.linalg.norm(p-foot,axis=1)/radius]


def record(seed):
    p,x,_,foot,r,lamps,gap,masks = scene(seed,4)
    target = (foot-lamps[:,:2])*(gap+r)/(lamps[:,2:]-gap-r)
    return inputs(p,x,foot,r),masks[0].astype(int)+2*masks[1],p-foot,target,x


def infer(net, p, x, foot, radius, contrast=None):
    if contrast is None or not .25 <= contrast <= 1:
        return None
    masks, offsets = decode(net.predict_proba(inputs(p,x,foot,radius)),p-foot)
    return masks, [v if np.linalg.norm(v)>1e-6 else None for v in offsets]


def decode(prob, offsets):
    # Bits identify blocked warm and cool lights. Both can be blocked.
    mask = np.c_[prob[:,1]+prob[:,3],prob[:,2]+prob[:,3]] >= .5
    directions = []
    for col in mask.T:
        center = offsets[col].mean(0) if col.sum()>=3 else np.zeros(2)
        directions.append(center)
    return mask, np.array(directions)


def assess(net,seeds,w):
    rows = []
    labels, predictions = [], []
    for seed in seeds:
        z,y,q,target,x = record(seed)
        mask,centers = decode(net.predict_proba(z),q)
        old = classify(x,w)
        merged = q[old].mean(0) if old.sum()>=3 else np.zeros(2)
        labels.extend(y)
        predictions.extend(mask[:,0].astype(int)+2*mask[:,1])
        iou = (y==3).sum()/max(1,(y>0).sum())
        rows.append((target,centers,merged,iou))
    print('F1 clear warm-only cool-only both',f1_score(labels,predictions,average=None))
    target,out,old,iou = map(np.array,zip(*rows))
    print('mean offset direction, old and new')
    for value in (old,out.mean(1)):
        error,n,total = angle(value,target.mean(1))
        print(round(error,3),n,total)
    for title,group in [('all',iou>=0),('separate',iou==0),
                        ('some overlap',(iou>0)&(iou<.5)),('high overlap',iou>=.5)]:
        print(title,group.sum())
        for j in range(2):
            error,n,total = angle(out[group,j],target[group,j])
            print(j,round(error,3),n,total)
    # Compare on identical eligible samples with estimates from both methods.
    common = (np.linalg.norm(out,axis=2)>1e-6).all(1)&(np.linalg.norm(old,axis=1)>0)
    for value in (old,out.mean(1)):
        print('paired mean',angle(value[common],target[common].mean(1))[:2])


if __name__=='__main__':
    with np.load(io.BytesIO(base64.b64decode(Path(__file__).with_name('shadow.b64').read_bytes()))) as a:
        w = dict(a)
    def dataset(start,n):
        pairs = [record(i)[:2] for i in range(start,start+n)]
        return [np.concatenate(col) for col in zip(*pairs)]
    x,y = dataset(50000,240)
    v,t = dataset(51000,60)
    net = MLPClassifier(hidden_layer_sizes=(32,16),activation='tanh',
                        batch_size=512,random_state=317,learning_rate_init=.002)
    scores = []
    for epoch in range(1,61):
        net.partial_fit(x,y,classes=np.arange(4))
        scores.append(f1_score(t,net.predict(v),average='macro'))
        if epoch>=15 and np.ptp(scores[-5:])<.004:
            break
    print('epochs validation macro F1',epoch,scores[-1])
    import stress
    for contrast in (.75,.5,.25):
        scene = lambda seed,level: stress.scene(seed,level,contrast)
        a,b = dataset(50000,240)
        check,labels = dataset(51000,60)
        hist=[]
        for step in range(1,41):
            net.partial_fit(np.vstack([a,x]),np.r_[b,y])
            hist.append(f1_score(labels,net.predict(check),average="macro"))
            if step>=10 and np.ptp(hist[-5:])<.005:
                break
        print("contrast",contrast,step,hist[-1],flush=True)
        if np.ptp(hist[-5:])>=.005:
            break
        x,y = np.vstack([a,x]),np.r_[b,y]
    scene = stress.scene
    np.savez('dual.npz',**{f'w{i}':a for i,a in enumerate(net.coefs_)},
             **{f'b{i}':a for i,a in enumerate(net.intercepts_)})
    for start,n in [(40000,200),(52000,400)]:
        print('start',start)
        assess(net,range(start,start+n),w)
