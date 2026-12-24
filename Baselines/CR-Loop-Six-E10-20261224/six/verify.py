import pandas as pd,numpy as np
d=pd.read_csv("Six-Axes.csv")
q=pd.read_csv("all_scores.csv.gz").query('k==8')
assert (q.groupby(['motion','id','rep','angle']).n.nunique()==1).all()
assert q.query('axis=="Z" and model=="new"').n.sum()==1740426
for m in ['object','camera']:
 for ax in ['X','Y','Z']:
  z=d[(d.axis==ax)&(d.motion==m)]
  for sub in [z,z[z.turn.str.startswith('Y')],z[~z.turn.str.startswith('Y')]]:
   print(m,ax,len(sub),*(f"{sub[key+'_old'].mean():.6f}/{sub[key+'_new'].mean():.6f}" for key in ('pos','coord_dir','coord_amp')))
print("new better counts")
print((d[['pos_gain','coord_dir_gain','coord_amp_gain']]>0).sum())
p=pd.read_csv('per_model.csv')
for m in ['camera','object']:
 for r in ['Y+','Y-']:
  a=p.query('motion==@m and turn==@r and axis=="Z"')
  print(m,r,(a[['pos_gain','coord_dir_gain','coord_amp_gain']]>0).sum().values)
