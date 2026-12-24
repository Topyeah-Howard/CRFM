import ctypes as C
from pathlib import Path
from gray import cv,np,contrast,fit
from repair import strength,junction,kernel,lut
local=C.CDLL(str(Path(__file__).with_name('local.so'))).local
local.argtypes=[C.c_int,C.c_int,C.c_void_p,C.c_void_p,C.c_void_p,C.c_int,C.c_float]
local.restype=None
def join(e,D,tol):
    out=np.zeros_like(e)
    local(*e.shape,e.ctypes.data,D.ctypes.data,out.ctypes.data,18,tol)
    # Exclude simple thickening when the candidate already touches one connected chain.
    code=cv.filter2D(e,cv.CV_16S,kernel,borderType=cv.BORDER_CONSTANT)
    out[~lut[code]]=0
    return out
def extract03(im):
    raw=cv.cvtColor(im,cv.COLOR_BGR2GRAY);D=strength(im)
    guide=None;stages=[]
    for j,(sigma,lo,hi,eps,tol) in enumerate(((1.45,54,123,1.65,.85),(.82,45,100,1.15,.75),(0,36,82,.85,.65))):
        g=contrast(cv.GaussianBlur(raw,(0,0),sigma) if sigma else raw)
        e=cv.Canny(g,lo,hi,L2gradient=True)>0
        if guide is not None:
            near=cv.dilate(guide,cv.getStructuringElement(cv.MORPH_ELLIPSE,(5,5)))>0
            e |= near & (cv.Canny(g,lo*.5,hi*.55,L2gradient=True)>0)
        e=e.astype('uint8')
        add=join(e,D,tol)
        cand=e|add
        if j==2:cand=junction(cand,D)
        guide=fit(cand,eps,False)[0]
        stages.append((e,add,cand,guide))
    return guide
