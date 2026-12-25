"""Analytic 30 Hz point histories. Only past XY/YUV measurements reach the model."""
import numpy as np
import itertools as it
import csv
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# midpoint is reference. Signed curvature spans concave, flat and convex.
ranges = dict(pigment=(.28,.84), hue=(-.18,.18), texture=(0,.26),
              frequency=(1,15), tilt=(-.45,.45), curvature=(-.65,.65),
              spin=(.02,.55), translation=(.05,.75), period=(5,41),
              depth=(3.5,7), camera=(0,.8), zoom=(125,215),
              light=(.4,1.5), azimuth=(-1.4,1.4), lamp_motion=(0,1.3),
              fill=(.04,.42), second=(0,.85), tint=(0,.65),
              gloss=(0,.6), sharpness=(4,60), shadow=(0,.9),
              softness=(.015,.4), bloom=(0,.4), exposure=(.6,1.4),
              noise=(0,.028), occlusion=(0,.28))
names = list(ranges)
D = len(names)
windows = [4,30,150,450,900,1800,3600]
pairs = list(it.combinations(range(D),2))


def plan(seed,reps,extra):
    rng = np.random.default_rng(seed)
    settings,labels,ids = [],[],[]
    def add(indices,values,label,idx):
        row = np.zeros(D)
        row[list(indices)] = values
        settings.append(row)
        labels.append(label)
        ids.append(idx)
    for rep in range(reps):
        # Common phase/noise seed for matched interventions.
        idx = seed+rep
        add([],[],'reference',idx)
        for i in range(D):
            for a in (-1,-.5,.5,1):
                add([i],[a],names[i],idx)
        for i,j in pairs:
            for a,b in it.product((-1,1),repeat=2):
                add([i,j],[a,b],names[i]+'+'+names[j],idx)
    for k in (4,8,D):
        for j in range(extra):
            add(rng.choice(D,k,replace=False),rng.uniform(-1,1,k),'mix'+str(k),seed+100+j+k*10000)
    return np.array(settings),np.array(labels),np.array(ids)


def simulate(rows,ids,continuous=False):
    bounds = np.array(list(ranges.values()))
    cfg = bounds.mean(1)+rows*np.ptp(bounds,axis=1)/2
    a = {key:cfg[:,i,None] for i,key in enumerate(names)}
    def p(key): return a[key]
    # Last measured time 0. The label is 15 frames later.
    t = np.r_[np.arange(-3599,1),15][None,:]/30.
    if continuous:
        t = np.arange(-3599,3616)[None,:]/30.
    phase = np.array([np.random.default_rng(i).uniform(0,2*np.pi,6) for i in ids]).T[:,:,None]
    w = 2*np.pi*t/p('period')
    u = .45*np.sin(phase[0])
    slope = p('tilt')+p('curvature')*u
    theta = np.arctan(slope)+p('spin')*np.sin(w+phase[1])
    depth = p('depth')+.3*np.sin(.73*w+phase[2])+.5*p('curvature')*u**2
    x = p('zoom')*(u+p('translation')*np.sin(w+phase[3])-p('camera')*np.cos(.45*w+phase[2]))/depth
    y = p('zoom')*(.23*np.cos(phase[0])+p('translation')*.5*np.cos(w+phase[3]))/depth
    albedo = p('pigment')*(1+p('texture')*np.cos(p('frequency')*u*6.28))
    lamp = p('azimuth')+p('lamp_motion')*np.sin(.61*w+phase[4])
    # Soft moving shadow band and local highlight halo are response proxies.
    shadow = .5+.5*np.tanh((np.cos(1.2*w+phase[5])-.45)/p('softness'))
    first = p('light')*np.maximum(0,np.cos(theta-lamp))*(1-p('shadow')*shadow)
    second = p('second')*np.maximum(0,np.cos(theta+.8-.4*np.sin(w+phase[0])))
    spec = p('gloss')*np.maximum(0,np.cos(theta-lamp/2))**p('sharpness')
    glow = p('bloom')*np.maximum(0,first+second+spec-.95)
    noise = np.stack([np.random.default_rng(int(i)+900000).normal(size=(3,t.size)) for i in ids])
    channels = []
    for j,sign in enumerate([1,0,-1]):
        light = p('fill')+first+second*(1+sign*p('tint'))
        value = p('exposure')*((albedo+sign*p('hue'))*light+spec+glow)
        channels.append(np.clip(value+noise[:,j]*p('noise'),0,1))
    r,g,b = channels
    luma = .299*r+.587*g+.114*b
    observed = np.stack([x,y,luma,.492*(b-luma),.877*(r-luma)],axis=2)
    # Occlusions only mask past observations. The anchor point is always visible.
    hidden = np.mod(w+phase[2],2*np.pi)<2*np.pi*p('occlusion')
    if continuous:
        clean = observed.copy()
        observed[hidden] = np.nan
        return observed,clean,theta,albedo
    hidden[:,-2:] = False
    observed[hidden] = np.nan
    target = np.c_[observed[:,-1,:3]-observed[:,-2,:3],theta[:,-2],albedo]
    return observed[:,:-1],target


def extract(h):
    anchor = h[:,-1,:]
    parts = [anchor]
    for n in windows:
        v = h[:,-n:,:]
        parts.extend([np.nanmean(v,1)-anchor,np.nanstd(v,1),
                      np.nanmin(v,1)-anchor,np.nanmax(v,1)-anchor,
                      np.isfinite(v[:,:,0]).mean(1,keepdims=True)])
    return np.column_stack(parts)


def build(plan):
    rows,labels,ids = plan
    xs,ys = [],[]
    for i in range(0,len(rows),64):
        h,y = simulate(rows[i:i+64],ids[i:i+64])
        xs.append(extract(h))
        ys.append(y)
    return np.vstack(xs),np.vstack(ys),labels,np.count_nonzero(rows,axis=1)


def metrics(delta):
    return np.c_[np.linalg.norm(delta[:,:2],axis=1),abs(delta[:,2])*255,
                 np.degrees(abs(delta[:,3])),abs(delta[:,4])]


def run():
    x,y,_,k = build(plan(317,6,1200))
    a,b,labels,l = build(plan(9200,4,600))
    print('train/test',len(x),len(a),flush=True)
    weights = {}
    with open('summary.csv','w') as f, open('conditions.csv','w') as detail:
        out,sub = csv.writer(f),csv.writer(detail)
        header = ['N','EPE','Y_MAE','normal_deg','albedo_MAE']
        out.writerow(['stage','frames','test']+header)
        sub.writerow(['stage','condition']+header)
        groups = [('all',l>=0),('single',l==1),('pairs',l==2),('mixed',l>=4),('all26',l==D)]
        for stage,limit in [('single',1),('pairs',2),('mixed',D)]:
            # Refit cumulative ridge objective exactly, with equal mass per difficulty.
            use = k<=limit
            wt = np.array([1/max(1,(k==j).sum()) for j in range(D+1)])[k[use]]
            wt = wt/wt.mean()
            for i,n in enumerate(windows):
                end = 5+21*(i+1)
                scaler = StandardScaler().fit(x[use,:end],sample_weight=wt)
                net = Ridge(alpha=5).fit(scaler.transform(x[use,:end]),y[use],sample_weight=wt)
                pred = net.predict(scaler.transform(a[:,:end]))
                err = metrics(pred-b)
                for label,mask in groups:
                    out.writerow([stage,n,label,int(mask.sum()),*err[mask].mean(0)])
                if n==3600:
                    for label in np.unique(labels):
                        mask = labels==label
                        sub.writerow([stage,label,int(mask.sum()),*err[mask].mean(0)])
                if stage=='mixed':
                    weights[str(n)] = np.c_[net.coef_/scaler.scale_,
                        net.intercept_-net.coef_@(scaler.mean_/scaler.scale_)]
                    assert np.allclose(pred,np.c_[a[:,:end],np.ones(len(a))]@weights[str(n)].T)
                print(stage,n,np.round(err[l>=4].mean(0),5),flush=True)
        print('hold mixed',metrics(b[l>=4]).mean(0)[:2])
    np.savez('history.npz',**weights)


if __name__=='__main__':
    run()
