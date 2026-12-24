import pandas as pd,numpy as np
d=pd.read_csv('recheck.csv')
assert len(d)==3360
a=d.groupby(['motion','order','mask','method','axis']).sum(numeric_only=True)
a['accuracy']=100*a.hits/a.nonzero
a['amp_mae']=a.amp/a.n;a['position_mae']=a.coord/a.n
a=a[['n','nonzero','hits','accuracy','amp_mae','position_mae']]
print(a.round(7).to_string())
a.to_csv('audit_scores.csv')
old=pd.read_csv('Feedback-Scores.csv').query('seconds==0 and model=="live"').set_index(['motion','axis']).sort_index()
r=a.xs(('normal','visible','network'),level=('order','mask','method'))
print((r.hits-old.hits).to_string())
print(pd.read_csv('probes.csv').iloc[:,3:].max())
