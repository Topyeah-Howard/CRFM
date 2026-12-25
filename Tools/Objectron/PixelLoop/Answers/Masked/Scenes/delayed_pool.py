from delayed_rank import np,names,views,weight
groups=[views(n) for n in names]
rows=[]
for i,test in enumerate(groups):
    w=weight(sum(groups[:i]+groups[i+1:],[]),0)
    for a,x,_ in test:
        order=(x[0]@w).argsort()
        rows.append([a[0,1],1+np.argmax(a[order,2])])
r=np.array(rows)
for label,v in [('all',r),('long',r[r[:,0]>=30])]:
    print(label,len(v),[(k,int(sum(v[:,1]<=k))) for k in [1,2,3,5,10,20]])
