import pandas as pd
d=pd.read_csv('old.csv')
x=d[d.seconds==0].groupby(['motion','axis']).sum(numeric_only=True)
a=pd.read_csv('previous.csv')
y=a[a.model=='gated'].set_index(['motion','axis']).sort_index()
print(x.hits-y.hits,(x.amp_sum/x.n-y.amp_mae))
assert (x.n==y.n).all() and (x.hits==y.hits).all()
