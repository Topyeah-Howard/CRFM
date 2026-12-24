from network import *
from score import label,names
import os,sys,pandas as pd
torch.set_num_threads(1);torch.set_grad_enabled(False)
models={}
for model,path in [('old','baseline.pt'),('new','weights/E10.pt')]:
 net=Loop().eval();net.load_state_dict(torch.load(path,weights_only=True));models[model]=net
def score(p,y,a):
 tr=p[:,1]-p[:,0];nn=(tr!=0).sum(1)
 assert (nn>0).all()
 def avg(z):return z.mean(-2,dtype=float)
 vals={'pos':avg(abs(y[:,:,1]-p[:,1]))}
 for tag,q in [('coord',y[:,:,1]-y[:,:,0]),('aux',a)]:
  err=abs(abs(q)-abs(tr))
  vals[tag+'_dir']=100*(tr*q>0).sum(-2)/nn
  vals[tag+'_amp']=avg(err)
  vals[tag+'_hit']=100*((err<=.1*abs(tr))&(tr!=0)).sum(-2)/nn
 return vals
