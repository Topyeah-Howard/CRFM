"""Observation owns object lifetimes. No mesh, parameter or editor feedback is read here."""
from pathlib import Path
from dataclasses import dataclass
import json,sys,time,os
import cv2 as cv
import numpy as np
from scipy.optimize import linear_sum_assignment
from observe import Observer,budget,motion,outline
cv.setNumThreads(1)

def contrast(f):
    # Optional current-frame, uniform-background input. No reference image.
    edge=np.vstack([f[0],f[-1],f[:,0],f[:,-1]]).astype('i')
    values,count=np.unique(edge,axis=0,return_counts=True)
    d=np.max(abs(f.astype('i')-values[count.argmax()]),axis=2).astype('u1')
    hi=cv.threshold(d,0,1,cv.THRESH_OTSU)[0]
    lo=cv.threshold(d[d<=hi],0,1,cv.THRESH_OTSU)[0]
    _,labels=cv.connectedComponents((d>lo).astype('u1'))
    return (labels!=0)&np.isin(labels,np.unique(labels[d>hi]))

@dataclass
class Detection:
    mask:np.ndarray
    center:np.ndarray
    extent:np.ndarray
    hist:np.ndarray
    moving:bool
    chroma:np.ndarray
    spread:float

def detect(f,fg,moving):
    n,labels,stats,centers=cv.connectedComponentsWithStats(fg.astype('u1'))
    chroma=cv.cvtColor(f,cv.COLOR_BGR2YCrCb)
    for k in range(1,n):
        m=labels==k
        hist=cv.calcHist([chroma],[1,2],m.astype('u1'),[16,16],[0,256,0,256])
        colors=chroma[m,1:].astype(float)
        yield Detection(m,centers[k],stats[k,2:4].astype(float),hist/hist.sum(),bool(moving[m].any()),colors.mean(0),np.linalg.norm(colors.std(0)))

class Observation:
    def __init__(self):
        self.active={}
        self.support={}
        self.serial=0
    def step(self,frame,ds,replaced=()):
        # A sensor can also explicitly end a lifetime, even at the same position.
        events=[]
        for key in replaced:
            self.active.pop(key);self.support.pop(key)
            events.append((key,'ended'))
        keys=list(self.active)
        cost=np.full((len(keys),len(ds)),np.inf)
        spatial=np.zeros_like(cost,dtype=bool)
        for i,key in enumerate(keys):
            old,when,velocity=self.active[key]
            for j,d in enumerate(ds):
                span=(d.extent+old.extent)/2
                distance=min(np.linalg.norm((d.center-p)/span) for p in
                    (old.center,old.center+velocity*(frame-when)))
                spatial[i,j]=distance<=1 or bool((old.mask&d.mask).any())
                same=np.minimum(old.hist,d.hist).sum()
                if spatial[i,j] and np.linalg.norm(d.chroma-old.chroma)<=d.spread+old.spread:
                    cost[i,j]=distance+1-float(same)
                # After a gap, an almost occluded last mask is a poor velocity cue.
                # Use only descriptor and kinematics of the largest visible support.
                if frame>when+1 and not np.isfinite(cost[i,j]):
                    _,pt,ext,color,spread,hist,at,vel=self.support[key]
                    dist=np.linalg.norm((d.center-pt-vel*(frame-at))/((ext+d.extent)/2))
                    if dist<=1 and np.linalg.norm(d.chroma-color)<=d.spread+spread:
                        spatial[i,j]=True
                        cost[i,j]=dist+1-float(np.minimum(hist,d.hist).sum())
        # When supports coalesce, no ownership is fabricated on the merged pixels.
        blocked=set()
        for j in range(len(ds)):
            near=np.where(spatial[:,j])[0]
            if len(near)>1 and np.count_nonzero(spatial[near].any(0))<len(near):
                blocked.add(j)
        if blocked:cost[:,list(blocked)]=np.inf
        matched={}
        if len(ds) and keys:
            r,c=linear_sum_assignment(np.where(np.isfinite(cost),cost,1e9))
            matched={j:keys[i] for i,j in zip(r,c) if np.isfinite(cost[i,j])}
        visible={}
        for j,d in enumerate(ds):
            if j in blocked:continue
            if j in matched:
                key=matched[j]
                previous,when,_=self.active[key]
                v=(d.center-previous.center)/(frame-when)
                kind='continue' if when==frame-1 else 'resume'
            else:
                prior=[keys[i] for i in np.where(spatial[:,j])[0] if keys[i] not in matched.values() and keys[i] in self.active]
                if not d.moving and not any(self.active[k][1]==frame-1 for k in prior):continue
                for old in prior:
                    del self.active[old],self.support[old];events.append((old,'ended'))
                self.serial+=1;key=self.serial;kind='changed' if prior else 'new';v=np.zeros(2)
            self.active[key]=(d,frame,v)
            if key not in self.support or d.mask.sum()>=self.support[key][0]:
                self.support[key]=(int(d.mask.sum()),d.center,d.extent,d.chroma,d.spread,d.hist,frame,v)
            visible[key]=d.mask;events.append((key,kind))
        for key in self.active.keys()-visible.keys():
            events.append((key,'unobserved'))
        return visible,events,sorted(blocked)

def tokens(f,m,obs,key,frame,stamp,occluded=None):
    # No neighbouring subject enters the texture, line extractor or Echo.
    rgb=np.zeros_like(f);rgb[m]=f[m]
    g=cv.cvtColor(rgb,cv.COLOR_BGR2GRAY)
    t=cv.subtract(g,cv.blur(g,(3,3)),dtype=cv.CV_16S).clip(-128,127).astype('i1').view('u1')
    t[~m]=0
    b=outline(m);s,d,_=obs.local_lines(rgb,m)
    lines=(s|d)&m&~b
    if occluded is not None:
        b=b&~occluded;lines=lines&~occluded
    o=np.stack([m*255,b*255,lines*255,t]).astype('u1')
    h,w=m.shape
    packs={}
    for name,mask in [('region',m),('outline',b),('line',lines)]:
        num,ids,stats,centers=cv.connectedComponentsWithStats(mask.astype('u1'))
        packs[name+'_owners']=np.full(num-1,key,'i')
        packs[name+'_areas']=stats[1:,4]/m.size
        packs[name+'_centers']=(centers[1:]+.5)/[w,h]
        if name!='region':
            xy=np.argwhere(mask)[:,::-1]
            packs[name+'_token_ids']=ids[mask]-1
            packs[name+'_xy']=(xy+.5)/[w,h]
    return dict(o=o,frame=frame,pts_ms=stamp,owner=key,**packs)

