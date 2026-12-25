"""Procedural voxel scenes. Coordinates x right, y up, z toward viewer."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

names = 'book cereal_box bottle cup laptop camera chair shoe bike'.split()
levels = [names[:2],names[2:4],names[4:6],names[6:8],names[8:]]
N = 72

def unit(a):
    return a / np.maximum(1e-9,np.linalg.norm(a,axis=-1,keepdims=True))

def scene(name,rng):
    X,Y,Z = np.ogrid[-1:1:72j,-1:1:72j,-1:1:72j]
    yaw = rng.uniform(-.85,.85)
    c,s = np.cos(yaw),np.sin(yaw)
    x,y,z = (X*c+Z*s)/rng.uniform(.87,1.08), (Y+.72)/rng.uniform(.85,1.06), (Z*c-X*s)/rng.uniform(.82,1.1)
    def box(a,b,d,w,h,t):
        return (abs(x-a)<w)&(abs(y-b)<h)&(abs(z-d)<t)
    def ball(a,b,d,w,h,t):
        return ((x-a)/w)**2+((y-b)/h)**2+((z-d)/t)**2<1
    def ring(a,b,r,t):
        return (np.hypot(x-a,y-b)-r)**2+z*z<t*t
    def bar(a,b,d,e,t):
        u=np.clip(((x-a)*(d-a)+(y-b)*(e-b))/((d-a)**2+(e-b)**2),0,1)
        return (x-a-u*(d-a))**2+(y-b-u*(e-b))**2+z*z<t*t
    r=np.hypot(x,z)
    if name=='book':
        m=box(0,.11,0,.55,.11,.38)|box(-.54,.11,0,.04,.12,.39)
    elif name=='cereal_box':
        m=box(0,.68,0,.42,.68,.16)
    elif name=='bottle':
        m=(y>=0)&(y<1.48)&(r<np.clip(.32-1.1*(y-.9),.13,.32))
        m|=(r<.16)&(abs(y-1.43)<.07)
    elif name=='cup':
        m=((r<.37)&(y>=0)&(y<.78)&((r>.30)|(y<.08)))|ring(.4,.4,.22,.065)
    elif name=='laptop':
        m=box(0,.05,0,.65,.05,.42)|box(0,.48,-.39,.65,.48,.045)
    elif name=='camera':
        m=box(0,.36,0,.56,.36,.23)|box(-.14,.76,0,.22,.08,.17)|((np.hypot(x,y-.36)<.29)&(z>0)&(z<.58))
    elif name=='chair':
        m=box(0,.69,0,.46,.065,.42)|box(0,1.08,-.37,.46,.4,.055)
        for i in [-1,1]:
            for j in [-1,1]:
                m|=box(.39*i,.34,.34*j,.05,.34,.05)
    elif name=='shoe':
        m=ball(0,.115,0,.74,.13,.31)|ball(-.27,.32,0,.43,.34,.31)|ball(.26,.21,0,.47,.19,.29)
        m&=~ball(-.38,.63,0,.21,.24,.21)
    else:
        m=ring(-.48,.34,.31,.045)|ring(.48,.34,.31,.045)
        for a,b,d,e in [(-.48,.34,-.22,.84),(-.48,.34,0,.34),(0,.34,-.28,.97),
                        (-.22,.84,.32,.84),(0,.34,.32,.84),(.48,.34,.26,1.05)]:
            m|=bar(a,b,d,e,.036)
        m|=box(-.28,.98,0,.14,.04,.08)|box(.26,1.06,0,.04,.04,.18)
    objs=np.zeros_like(m,dtype=np.uint8)
    objs[np.broadcast_to(Y<-.72,m.shape)]=1
    objs[:,:,0:2]=2
    for sign in [-1,1]:
        objs[(abs(X-sign*.84)<.11)&(Y<rng.uniform(-.3,.65))&(abs(Z-rng.uniform(-.8,-.45))<.12)]=3
    objs[m]=4
    return objs

def sample(name,seed,count,seconds=None):
    rng=np.random.default_rng(seed)
    labels=scene(name,rng)
    occ=labels>0
    # Orthographic camera looking down toward the support plane.
    ix,iy,iz=np.where(occ)
    row=np.rint(iy*.94-iz*.34).astype(int)+N
    depth=np.full((N,2*N),-1)
    np.maximum.at(depth,(ix,row),iz+iy)
    visible=(depth[ix,row]==iz+iy)
    ids=labels[ix,iy,iz]
    choices=np.concatenate([rng.choice(np.flatnonzero(visible & mask),n)
        for mask,n in [(ids==4,count*3//4),(ids!=4,count-count*3//4)]])
    p=np.c_[ix,iy,iz][choices]
    ids=ids[choices]
    n=unit(-np.stack(np.gradient(gaussian_filter(occ.astype(float),1)),axis=-1)[tuple(p.T)])
    eye=unit(np.array([0,.34,.94]))
    tex=np.sin(p@rng.uniform(.08,.85,3))+np.sin(p@rng.uniform(.25,1.5,3))
    pigment=(rng.uniform(.1,.88,(5,3))[ids]+.085*tex[:,None]+rng.normal(0,.025,(count,3))).clip(.03,.96)
    gloss=rng.uniform(.03,.9,5)[ids,None]
    exposure=rng.uniform(.78,1.24,(count,1))
    ambient=rng.uniform(.07,.29,(count,3))
    if seconds is not None:
        exposure[:]=exposure[0]
        ambient[:]=ambient[0]
    rgb=pigment*ambient
    inputs=[pigment,gloss,exposure,ambient,n]
    white=rng.random(count)<.4
    for j in range(2):
        ray=unit(rng.uniform([-1,.12,-.55],[1,1,1],(count,3)))
        color=rng.uniform(.58,1,(count,3))
        color[white]=1
        power=rng.uniform(.15,1.25,(count,1))
        if seconds is not None:
            phase=seconds*.105+j*2.3
            ray[:]=unit(np.array([np.cos(phase),.68,.35+.65*np.sin(phase)]))
            power[:]=power[0]
            color[:]=color[0]
        vis=np.zeros((count,1))
        for _ in range(3):
            path=p[:,None,:]+1.6*n[:,None,:]+unit(ray+rng.normal(0,.045,ray.shape))[:,None,:]*np.arange(1,105,1.45)[None,:,None]
            hit=map_coordinates(occ,path.transpose(2,0,1),order=0,mode='constant',cval=0)
            vis[:,0]+=(~hit.any(1))/3
        diffuse=(n*ray).sum(1,keepdims=True).clip(0)
        spec=(n*unit(ray+eye)).sum(1,keepdims=True).clip(0)**20
        inputs.extend([color,power,vis,diffuse,spec])
        rgb+=vis*power*color*(pigment*diffuse+.28*gloss*spec*(diffuse>0))
    signal=(exposure*rgb).clip(0,1)
    def yuv(a):
        r,g,b=a.clip(0,1).T**(1/2.2)
        y=.299*r+.587*g+.114*b
        return np.c_[y,.492*(b-y),.877*(r-y)]
    noisy=yuv(signal+rng.normal(size=signal.shape)*np.sqrt(.00001+.00018*signal))
    return np.hstack(inputs),yuv(signal),noisy,ids==4
