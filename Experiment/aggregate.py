import pandas as pd
import numpy as np
d=pd.concat([pd.read_csv(t+'.csv') for t in ['old','control','live']])
assert len(d)==9072 and d.groupby(['motion','id','axis']).n.nunique().max()<=2
assert d[d.seconds>0].groupby(['motion','id','axis']).n.nunique().max()==1
for group,file in [([],'Feedback-Scores'),(['shape'],'by_shape'),(['shape','id'],'by_id')]:
 a=d.groupby(['motion','seconds','model',*group,'axis'],sort=False).sum(numeric_only=True)
 a['direction_pct']=100*a.hits/a.nonzero
 for col in ['amp','delta','coord']:a[col+'_mae']=a[col+'_sum']/a.n
 a=a[['n','nonzero','hits','direction_pct','amp_mae','delta_mae','coord_mae']]
 a.to_csv(file+'.csv',encoding='utf-8-sig',float_format='%.10f')
 if not group:
  for metric in ['direction_pct','amp_mae','coord_mae']:
   print(a.reset_index().pivot(index=['motion','seconds'],columns=['axis','model'],values=metric).round(6 if metric!='direction_pct' else 3).to_string())
