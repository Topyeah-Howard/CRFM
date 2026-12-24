from model import *
import ctypes as ct
fn=ct.CDLL('./libfast.so').project
fn.restype=None
def project(w,x,m):
 D=rotation(w[None].double())[0].contiguous().numpy()
 uv=np.ascontiguousarray(x,'f');v=np.ascontiguousarray(m,'u1')
 assert uv.shape==(*v.shape,2) and D.shape==(len(v),3,3)
 out=np.empty((*v.shape,3),'f')
 fn(*v.shape,*[ct.c_void_p(b.ctypes.data) for b in (D,uv,v,out)])
 return out
