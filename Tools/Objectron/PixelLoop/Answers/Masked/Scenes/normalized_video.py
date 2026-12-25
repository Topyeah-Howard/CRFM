"""Use normalized images for alignment and raw patches for brightness."""
import autonomous as a
from autonomous import cv,np
raw_lk=cv.calcOpticalFlowPyrLK
cache=[]
def normalized(im):
    for key,value in cache:
        if key is im: return value
    f=im.astype('f')
    hi=f-cv.GaussianBlur(f,(0,0),2.5)
    image=(128+36*hi/np.sqrt(cv.GaussianBlur(hi*hi,(0,0),3)+9)).clip(0,255).astype('u1')
    cache.append((im,image))
    del cache[:-2]
    return image
def lk(u,v,*args,**kwargs):
    return raw_lk(normalized(u),normalized(v),*args,**kwargs)

if __name__=='__main__':
    a.extract('-norm',lk)
