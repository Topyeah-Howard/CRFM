from subjects import *
from sequence import probe,frames,require

def describe(mask):
    y,x=np.where(mask)
    area=len(x)
    z=(x-x.mean())+1j*(y-y.mean())
    # A principal axis is defined modulo pi. Isotropic supports supply no angle.
    moment=(z*z).sum()
    return np.array([x.mean(),y.mean()]),np.log(area)/2,(np.angle(moment)/2 if moment else None)

def measurement(old,t,mask,col,lines):
    pt,size,angle=describe(mask)
    vel=np.zeros(2);omega=growth=0.
    if old:
        dt=t-old['t']
        vel=(pt-old['pt'])/dt
        growth=(size-old['size'])/dt
        if angle is not None and old['angle'] is not None:
            omega=np.angle(np.exp(2j*(angle-old['angle'])))/(2*dt)
    return dict(pt=pt,size=size,angle=angle,vel=vel,omega=omega,growth=growth,
                mask=mask,col=col,t=t,lines=lines)

def propagate(old,t):
    dt=t-old['t']
    a=dt*old['omega']
    h,w=old['mask'].shape
    scale=np.exp(np.clip(dt*old['growth'],-old['size'],np.log(np.hypot(w,h))))
    mat=scale*np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    shift=old['pt']+old['vel']*dt-mat@old['pt']
    transform=np.c_[mat,shift]
    def warp(m):
        return cv.warpAffine(m.astype('u1'),transform,(w,h),flags=cv.INTER_NEAREST)>0
    return warp(old['mask']),old['col'],warp(old['lines']),transform

def observe(src,root,simple):
    c=probe(src)
    root.mkdir(parents=True,exist_ok=False)
    tracker=Observation()
    obs=Observer(Path(__file__).parent/'ROI',cache=simple)
    prev=None
    rows=[]
    history={}
    for i,t,f in frames(c):
        time_s=float(t)
        fg=budget(contrast(f) if simple else obs.segment(f))
        ds=list(detect(f,fg,motion(prev,f,fg)))
        prev=f
        visible,events,blocked=tracker.step(i,ds)
        predicted={}
        for key,hist in history.items():
            if key not in tracker.active or key in visible:continue
            predicted[key]=propagate(hist,time_s)
        # Trusted ownership requires unambiguous observed colour inside predicted support.
        # Do not update identity, velocity or clean shape from merged components.
        partial={}
        if blocked and predicted:
            channels=cv.cvtColor(f,cv.COLOR_BGR2YCrCb)[:,:,1:]//16
            for j in blocked:
                group={k:a[0] for k,a in predicted.items() if (a[0]&ds[j].mask).any()}
                if len(group)<2:continue
                hits={k:p&ds[j].mask&(predicted[k][1][channels[:,:,0],channels[:,:,1]]>0)
                      for k,p in group.items()}
                distinct=np.sum(list(hits.values()),axis=0)==1
                for k,hit in hits.items():
                    if (hit&distinct).any():partial[k]=partial.get(k,False)|(hit&distinct)
        keys={}
        for k,event in events:
            if event=='ended':
                history.pop(k,None)
                continue
            folder=root/f'owner-{k:04d}'
            folder.mkdir(exist_ok=True)
            m=visible.get(k,partial.get(k))
            if m is not None:
                edge=None
                if k in partial:
                    edge=cv.dilate((fg&~m).astype('u1'),np.ones((3,3),'u1'))>0
                data=tokens(f,m,obs,k,i,time_s*1000,edge)
                if k in visible:
                    history[k]=measurement(history.get(k),time_s,m,tracker.active[k][0].hist,data['o'][2]>0)
                np.savez_compressed(folder/f'obs{i:07d}.npz',**data)
            if k in predicted:
                p=predicted[k][0]
                np.savez_compressed(folder/f'prior{i:07d}.npz',owner=k,frame=i,support=p,lines=predicted[k][2],transform=predicted[k][3])
            keys[k]=dict(event=event,source='full' if k in visible else 'partial' if k in partial else 'missing',
                         merged=bool(k in predicted and any((predicted[k][0]&ds[j].mask).any() for j in blocked)))
        rows.append(dict(frame=i,time=time_s,owners=keys))
    require(len(rows)==len(c['timestamps']),'truncated source')
    (root/'timeline.json').write_text(json.dumps(dict(**c,rows=rows)))
    print('read',len(rows),'tracks',tracker.serial,flush=True)
