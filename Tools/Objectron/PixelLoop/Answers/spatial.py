"""Cast-shadow curriculum on analytical surface samples, independent of E10."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from pathlib import Path
import base64, io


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


def classify(x,w):
    for i in range(2):
        x = np.tanh(x@w[f'w{i}']+w[f'b{i}'])
    return (x@w['w2']+w['b2']).ravel()>=0


def spatial_features(points, mask, foot, radius):
    """Plane coordinates relative to known object footprint. No lamp inputs."""
    q = points[mask]-foot
    if len(q)<3:
        return np.zeros(7)
    center = q.mean(0)
    spread = np.sqrt(np.maximum(0,np.linalg.eigvalsh(np.cov(q.T))))
    area = len(q)*16/len(points)
    clipped = (np.abs(points[mask])>1.9).any(1).mean()
    return np.r_[center,np.linalg.norm(center),spread,area/(np.pi*radius**2),clipped]


def sample(seed,level,w):
    p,x,s,foot,r,lamps,gap,masks = scene(seed,level)
    measured = spatial_features(p,classify(x,w),foot,r)
    ideal = spatial_features(p,s>1e-6,foot,r)
    # For two sources use the mean of their projected center offsets.
    height = gap+r
    offsets = (foot-lamps[:,:2])*height/(lamps[:,2:]-height)
    target = offsets.mean(0)
    return np.r_[foot,r,measured,ideal,gap,target]


def fit_gap(rows):
    model = HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=9,
            random_state=317,loss='absolute_error')
    return model.fit(rows[:,:10],rows[:,-3])


def infer(points,x,foot,radius,w,model):
    """Use on the same 400-site, 4 by 4 plane sampling scheme as training."""
    mask = classify(x,w)
    features = spatial_features(points,mask,foot,radius)
    offset = features[:2]
    length = np.linalg.norm(offset)
    return dict(shadow_sites=int(mask.sum()), offset=offset,
                direction=offset/length if length>1e-6 else None,
                gap=float(model.predict(np.r_[foot,radius,features][None])[0])
                    if mask.sum()>=3 else None)


def angle(center,target):
    valid = np.linalg.norm(target,axis=1)>.05
    ok = valid & (np.linalg.norm(center,axis=1)>1e-6)
    dot = (center[ok]*target[ok]).sum(1)
    cross = center[ok,0]*target[ok,1]-center[ok,1]*target[ok,0]
    return np.degrees(np.arctan2(abs(cross),dot)).mean(),ok.sum(),valid.sum()


def run():
    weights = base64.b64decode(Path(__file__).with_name('shadow.b64').read_bytes())
    with np.load(io.BytesIO(weights)) as archive:
        w = dict(archive)
    for level in (1,2,3,4):
        train = np.array([sample(i,level,w) for i in range(30000,30800)])
        test = np.array([sample(i,level,w) for i in range(40000,40200)])
        truth = test[:,-3]
        print('level',level,'median baseline MAE',np.mean(abs(truth-np.median(train[:,-3]))))
        for key,cols in [('foot+radius',[0,1,2]),('predicted',list(range(10))),
                         ('ideal',[0,1,2]+list(range(10,17)))]:
            model = HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=9,
                     random_state=317,loss='absolute_error')
            if key=='predicted':
                model = fit_gap(train)
                p,x,_,foot,r,*_ = scene(40000,level)
                result = infer(p,x,foot,r,w,model)
                assert np.allclose(result['offset'],test[0,3:5])
            else:
                model.fit(train[:,cols],train[:,-3])
            pred = model.predict(test[:,cols])
            print(key,'gap MAE',round(abs(pred-truth).mean(),5))
            if key!='foot+radius':
                print('angle MAE, covered, eligible',angle(test[:,cols[3:5]],test[:,-2:]))


if __name__=='__main__':
    run()
