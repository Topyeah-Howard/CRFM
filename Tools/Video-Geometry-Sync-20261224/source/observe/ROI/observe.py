from pathlib import Path
import cv2 as cv,numpy as np
def budget(mask):
 # 0.1 percent inclusive. Components count only their visible pixels.
 n,ids,stats,_=cv.connectedComponentsWithStats(mask.astype("u1"),connectivity=8)
 keep=stats[:,cv.CC_STAT_AREA].astype("i8")*1000>=mask.size
 keep[0]=False
 return keep[ids]

from stage03 import extract03
def outline(a):
 return a & ~cv.erode(a.astype('u1'),np.ones((3,3),'u1')).astype(bool)
def motion(prev,now,fg):
 out=np.zeros_like(fg)
 if prev is None or not fg.any() or fg.all() or np.array_equal(prev,now):return out
 gray=lambda x:cv.cvtColor(x,cv.COLOR_BGR2GRAY)
 flow=cv.calcOpticalFlowFarneback(gray(now),gray(prev),None,.5,3,15,3,5,1.2,0)
 xy=np.indices(fg.shape)[::-1].transpose(1,2,0).astype('f').copy()
 p=xy[~fg];q=(xy+flow)[~fg]
 if len(p)<3:return out
 A=cv.estimateAffine2D(p,q,method=cv.LMEDS)[0]
 if A is None or not np.isfinite(A).all():return out
 r=np.linalg.norm(flow-(cv.transform(xy,A)-xy),axis=-1)
 n,l=cv.connectedComponents(fg.astype('u1'))
 for k in range(1,n):
  m=l==k;b=r[~fg].astype(float);a=r[m].astype(float)
  if np.median(a)<=np.median(b):continue
  both=np.r_[a,b];size=len(both)
  pooled=(a.var()*len(a)+b.var()*len(b))/size
  if size*np.log((both.var()+np.finfo(float).eps)/(pooled+np.finfo(float).eps))>np.log(size):out|=m
 return out
class Observer:
 def __init__(self,weights,cache=False):
  self.dex=cv.dnn.readNetFromONNX(str(Path(weights)/'dex.onnx'))
  if not cache:
   self.path=str(Path(weights)/'silueta.onnx')
   self.shape=None
 def compile(self,H,W):
  if hasattr(self,"seg"):
   del self.seg
   import gc
   gc.collect()
  import openvino as ov
  core=ov.Core();m=core.read_model(self.path)
  # ONNX export hardcoded the skip tensors at five spatial scales.
  # Retarget only the output shapes, not the interpolation or learned kernels.
  shape=np.array([H,W],dtype=np.int64)
  for n in m.get_ordered_ops():
   if n.get_type_name()=='Interpolate':
    size=n.input_value(1).get_node().data.copy()
    assert (320%size[-2:]==0).all()
    size[-2:]=shape//(320//size[-2:])
    n.input(1).replace_source_output(ov.opset13.constant(size).output(0))
  m.get_parameters()[0].set_partial_shape(ov.PartialShape([1,3,H,W]));m.validate_nodes_and_infer_types()
  assert list(m.output(0).shape)==[1,1,H,W]
  self.seg=core.compile_model(m,'CPU',{'INFERENCE_NUM_THREADS':1,'INFERENCE_PRECISION_HINT':'f32'})
  self.shape=(H,W)
 def segment(self,f):
  h,w=f.shape[:2];H,W=[(v+31)//32*32 for v in (h,w)]
  if self.shape!=(H,W):self.compile(H,W)
  a=cv.copyMakeBorder(f,0,H-h,0,W-w,cv.BORDER_REPLICATE)[:,:,::-1].astype('f')
  a=(a/max(a.max(),1)-[.485,.456,.406])/[.229,.224,.225]
  p=self.seg([a.transpose(2,0,1)[None].astype('f')])[0][0,0,:h,:w]
  p=(p-p.min())/max(np.ptp(p),np.finfo('f').eps)
  return (255*p).astype('u1')>=128
 def local_lines(self,f,moving):
  s=np.zeros_like(moving);d=s.copy();calls=0
  n,l,stats,_=cv.connectedComponentsWithStats(moving.astype('u1'))
  for i,(x,y,w,h,area) in enumerate(stats[1:],1):
   sl=np.s_[y:y+h,x:x+w];m=l[sl]==i
   _,ids=cv.distanceTransformWithLabels((~m).astype('u1'),cv.DIST_L2,5,labelType=cv.DIST_LABEL_PIXEL)
   crop=f[sl][m][ids-1]
   H,W=[max(16,(v+15)//16*16) for v in (h,w)]
   y0,x0=(H-h)//2,(W-w)//2
   tile=cv.copyMakeBorder(crop,y0,H-h-y0,x0,W-w-x0,cv.BORDER_REPLICATE)
   cut=np.s_[y0:y0+h,x0:x0+w]
   s[sl]|=extract03(tile)[cut].astype(bool)&m
   self.dex.setInput(cv.dnn.blobFromImage(tile,1.,(W,H),(103.5,116.2,123.6)))
   p=self.dex.forward('block_cat').squeeze()[cut]
   v=1/(1+np.exp(-p));g=cv.normalize(v[m],None,0,255,cv.NORM_MINMAX,cv.CV_8U)
   d[sl][m]=cv.threshold(g,0,1,cv.THRESH_OTSU)[1].ravel().astype(bool)
   calls+=1
  return s,d,calls
 def run(self,prev,f,fg=None):
  if fg is None:fg=self.segment(f)
  assert fg.shape==f.shape[:2]
  moving=budget(motion(prev,f,budget(fg)));s,d,calls=self.local_lines(f,moving)
  return np.stack([fg,moving,outline(moving),s,d,(s|d)&~outline(moving)]),calls
