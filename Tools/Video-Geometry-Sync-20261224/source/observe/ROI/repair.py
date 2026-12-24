import cv2 as cv,numpy as np
from gray import fit,cascade,contrast
kernel=np.array([[1,2,4],[128,0,8],[64,32,16]],'f')
def islands(i):
 a=((i&kernel.astype(int))>0).astype('uint8')
 return cv.connectedComponents(a,connectivity=8)[0]-1
lut=np.array([islands(i)>=2 for i in range(256)])
def strength(frame):
 g=cv.cvtColor(frame,cv.COLOR_BGR2GRAY)
 # Only measured intensity differences on the current four incident bonds.
 vals=np.zeros_like(g)
 for a,b,x,y in [(g[1:],g[:-1],vals[1:],vals[:-1]),(g[:,1:],g[:,:-1],vals[:,1:],vals[:,:-1])]:
    d=cv.absdiff(a,b)
    np.maximum(x,d,out=x);np.maximum(y,d,out=y)
 return vals
def junction(edge,D,threshold=18):
 # Recover only high-contrast samples between locally disconnected neighbours.
 code=cv.filter2D(edge,cv.CV_16S,kernel,borderType=cv.BORDER_CONSTANT)
 add=(edge==0)&lut[code]&(D>=threshold)
 return (edge|add).astype('uint8')
def next_pass(frame):
 s,_,_,_=cascade(frame);e=s[-1][0]
 j=junction(e,strength(frame))
 return fit(j,.85,True)
