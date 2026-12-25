"""Cast-shadow curriculum on analytical surface samples, independent of E10."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from pathlib import Path
import base64, io


def scene(seed, level, contrast=1.):
    r = np.random.default_rng(seed)
    u = r.uniform
    p = np.c_[u(-2,2,(400,2)),np.zeros(400)]
    blocker = np.r_[u(-.65,.65,2),u(.8,1.5)]
    velocity = np.r_[u(-.25,.25,2),0]
    radius = u(.32,.65)
    lamps = u([-1.8,-1.8,3.4],[1.8,1.8,5],(2,3))
    speeds = np.c_[u(-.28,.28,(2,2)),np.zeros(2)]
    colors = np.array([[1,.88,.78],[.48,.72,1.]])
    colors = colors.mean(0)+contrast*(colors-colors.mean(0))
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
        masks = []
        for j in range(1 + int(level>=4)):
            lamp = lamps[j]+(speeds[j]*t if level>=3 else 0)
            ray = lamp-p
            d2 = (ray*ray).sum(1)
            k = np.clip(((center-p)*ray).sum(1)/d2,0,1)
            hit = np.linalg.norm(p+k[:,None]*ray-center,axis=1)<radius
            masks.append(hit)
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
    # Only the generator can see the actual vertical gap and per-lamp masks.
    return p[:,:2], x, shadow, blocker[:2], radius, lamps[:len(masks)], blocker[2]-radius, masks


from scipy.special import softmax
from sklearn.metrics import f1_score


def predict(x,w):
    for i in range(2):
        x = np.tanh(x@w[f'w{i}']+w[f'b{i}'])
    return softmax(x@w['w2']+w['b2'],axis=1)


if __name__=='__main__':
    from dual import inputs, decode, angle
    with np.load('dual.npz') as archive:
        w = dict(archive)
    for contrast in (1,.75,.5,.25,0):
        truth, guesses, targets, outputs = [], [], [], []
        for seed in range(53000,53200):
            p,x,s,foot,r,lamps,gap,m = scene(seed,4,contrast)
            mask,c = decode(predict(inputs(p,x,foot,r),w),p-foot)
            truth.extend(m[0].astype(int)+2*m[1])
            guesses.extend(mask[:,0].astype(int)+2*mask[:,1])
            targets.extend((foot-lamps[:,:2])*(gap+r)/(lamps[:,2:]-gap-r))
            outputs.extend(c)
        print(contrast,f1_score(truth,guesses,average=None),angle(np.array(outputs),np.array(targets)))
