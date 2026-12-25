from calibrate import names,np,features,error,ExtraTreesRegressor
data=[np.load(n+'-tracks.npy') for n in names]
visual=[np.load(n+'-visual.npy') for n in names]
pooled=[]
for i,(name,test) in enumerate(zip(names,data)):
    train=np.vstack(data[:i]+data[i+1:])
    valid=train[:,16]>0
    e=error(train)[valid]
    errors=error(test)
    out=[]
    for cols in [[],[0,2],[0,2,1],[0,2,3,4],[0,2,1,3,4]]:
        x=[np.c_[features(d),v[:,cols]] for d,v in zip(data,visual)]
        net=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=80,random_state=51)
        net.fit(np.vstack(x[:i]+x[i+1:])[valid],e[:,:1]-e[:,1:])
        gain=net.predict(x[i])
        choice=np.argmax(np.c_[np.zeros(len(test)),gain],axis=1)
        out.append(errors[np.arange(len(test)),choice])
    a=np.column_stack(out)
    print(name,a.mean(0),np.percentile(a,95,axis=0),flush=True)
    pooled.append(np.c_[visual[i][:,0],a])
a=np.vstack(pooled)
for threshold in [0,1,30,90]:
    v=a[a[:,0]>=threshold,1:]
    if len(v): print('age >=',threshold,len(v),v.mean(0),np.percentile(v,95,axis=0))
