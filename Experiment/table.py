import pandas as pd
a=pd.read_csv('Feedback-Scores.csv')
for k,b in a.groupby('motion'):
 print(k)
 for d in [1,2,4,8,12,0]:
  w=b[b.seconds==d].set_index(['model','axis'])
  print(d,*['→'.join(format(w.loc[(t,j),m]*f,'.2f' if f==1 else '.3f') for t in ['old','live']) for m,f in [('direction_pct',1),('amp_mae',1000)] for j in 'XYZ'], 'ctrZ',round(w.loc[('control','Z'),'direction_pct'],3),round(w.loc[('control','Z'),'amp_mae']*1000,3), 'N',w.iloc[0].n)
