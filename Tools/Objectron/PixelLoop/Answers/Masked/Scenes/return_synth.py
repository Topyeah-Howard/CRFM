"""Reacquire individual patches after a controlled blackout."""
import numpy as np
from scipy.ndimage import gaussian_filter,map_coordinates
def trial(seed,gap):
    rng=np.random.default_rng(seed)
    tex=gaussian_filter(rng.normal(size=(64,41,41)),(0,1.5,1.5))
    tex=120+tex/tex.std()*31
    # Repeated textures make the gallery ambiguous.
    tex[32:]=.82*tex[:32]+.18*tex[32:]
    y,x=np.mgrid[-10:11:2,-10:11:2]
    rates=rng.uniform(-1,1,(64,1,1))
    def view(t):
        angle=.5*np.sin(t*.08)*rates
        c,s=np.cos(angle),np.sin(angle)
        u=x*c-y*s+20+1.7*np.sin(.12*t)*rates
        v=x*s+y*c+20
        ids=np.broadcast_to(np.arange(64)[:,None,None],u.shape)
        a=map_coordinates(tex,[ids,v,u],order=1)
        a*=1+.25*np.sin(.72*t+rates)
        a*=1-.46*np.clip((x+9*np.sin(t*.51+rates))/4,0,1)
        return (a+rng.normal(0,3,a.shape)).clip(0,255).reshape(64,-1)
    def norm(a):
        b=a-a.mean(1,keepdims=True)
        return b/np.linalg.norm(b,axis=1,keepdims=True)
    bank=np.stack([view(t) for t in np.linspace(-4,0,9)])
    # No observations during the gap. Randomize candidate order at return.
    order=rng.permutation(64)
    curr=view(gap)[order]
    raw=-((bank[-1,:,None]-curr)**2).mean(2)
    n=norm(curr)
    score=np.stack([norm(v)@n.T for v in bank])
    return np.stack([order[m.argmax(1)]==np.arange(64) for m in [raw,score[-1],score.max(0)]])
for gap in [1,5,15,30,60,120]:
    print(gap,np.hstack([trial(s,gap) for s in range(20)]).mean(1))
