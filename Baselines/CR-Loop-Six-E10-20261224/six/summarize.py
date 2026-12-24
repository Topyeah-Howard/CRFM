import pandas as pd,numpy as np,os
r=pd.concat([pd.read_csv('tmp/paired%d.csv.gz'%i) for i in range(4)],ignore_index=True)
assert len(r)==6048*2*3*3
vals=['pos','coord_dir','coord_amp','coord_hit','aux_dir','aux_amp','aux_hit']
r.to_csv('all_scores.csv.gz',index=False,float_format='%.9g')
def save(name,d,grp):
 keys=['motion']+grp+['axis']
 u=d.groupby(keys+['model'])[vals].mean().unstack('model')
 s=pd.DataFrame(index=u.index)
 for v in vals:
  for m in ['old','new']:s[v+'_'+m]=u[v,m]
  s[v+'_gain']=(s[v+'_new']-s[v+'_old'])*(1 if v.endswith(('dir','hit')) else -1)
 s.reset_index().to_csv(name+'.csv',index=False,float_format='%.9g',encoding='utf-8-sig')
 return s.reset_index()
z=r.query('k==8')
d=save('Six-Axes',z,['turn'])
save('angles',z,['turn','angle']);save('shapes',z,['shape','turn']);save('overall',z,[]);save('interaction',r,['k','turn'])
save('by_angle',z,['angle'])
v=save('per_model',z,['id','turn'])
if os.path.exists('../conditions/by_turn.csv'):
 a=d.merge(pd.read_csv('../conditions/by_turn.csv'),on=['motion','turn','axis'])
 for c in vals:
  print(c,'baseline discrepancy',abs(a[c+'_old']-a[c]).max())
  assert abs(a[c+'_old']-a[c]).max()<.03
print(d.query('axis=="Z"').round(4).to_string(index=False))
