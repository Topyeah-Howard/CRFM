from feedback import *
import csv
torch.set_grad_enabled(False)
net=Feedback();net.load_state_dict(torch.load('live10.pt',weights_only=True))
H,S=torch.load('te.pt',weights_only=True)
with open('weights.csv','w') as out:
 f=csv.writer(out);f.writerow(['motion','id','mean_abs_structure_gate_shift','mean_abs_motion_gate_shift'])
 for i in range(168):
  data=np.load(f'cache/te{i}.npz')
  h,s=H[i:i+1,:-1],S[i:i+1,:-1]
  _,e=net.run(h,s,data['p'][None,:-1,:,:2],data['m'][None,:-1])
  def gate(e):return 2*net.modulate(torch.cat([h,s,e],-1)).sigmoid()
  shift=abs(gate(e)-gate(e*0))[0,239:]
  f.writerow([['object','camera'][i%2],i//2,shift[:,48:].mean().item(),shift[:,:48].mean().item()])
