from boundary_time import *
tr=np.vstack([sequence(s+10*i,i,j)[::5] for i in range(3) for s in [10,11,12] for j in [0,.25,.5,1,2]])
model=ExtraTreesClassifier(n_estimators=48,min_samples_leaf=10,random_state=71)
model.fit(tr[:,:13],tr[:,-4:])
for sigma in [0,.25,.5,1,2]:
    test=np.vstack([sequence(s,2,sigma) for s in [201,202,203]])
    print(sigma,f1_score(test[:,-4:],model.predict(test[:,:13]),average=None))
