from feedback import *
from inference import features2
@torch.inference_mode()
def predict(uv,visible):
 """Return only the predicted XYZ at t+1, shape [T,N,3], NaNs for hidden inputs."""
 x=np.asarray(uv,float);m=np.asarray(visible,bool)
 if x.shape!=(*m.shape,2) or m.ndim!=2 or len(m)<1 or m.sum(1).min()<10 or not np.isfinite(x[m]).all():raise ValueError('Invalid visible tracks')
 x=np.where(m[...,None],x,0.)
 s,q=features2(x,m)
 if not len(s):s=np.zeros((1,24,64),'f')
 h,f=encode(torch.tensor(q[None]),torch.tensor(s[None]))
 net=Feedback()
 net.load_state_dict(torch.load('live10.pt',weights_only=True));net.eval()
 return net.run(h,f,x[None],m[None])[0][0]
