"""Search first and second order interactions in linear sensor space."""
from residual_cross import sample,groups,datasets,mae,np
from sklearn.preprocessing import PolynomialFeatures
def experiment(missing):
    data=[sample(a,missing) for a in datasets]
    def design(x):
        cols={}
        for name,z in zip(groups,x):
            for j in range(1,z.shape[1]):
                cols[name+str(j)]=z[:,j]
        poly=PolynomialFeatures(2,include_bias=False,interaction_only=True)
        mat=poly.fit_transform(np.column_stack(list(cols.values())))
        return mat,poly.get_feature_names_out(list(cols))
    x,r,p=data[0]
    truth=(p.ravel()+r).clip(0,1)
    valid=(truth>.0001)&(truth<.9999)
    A,names=design(x)
    coef=np.linalg.lstsq(A[valid],truth[valid]**2.2-x[0][valid,0],rcond=1e-9)[0]
    selected=abs(coef)>.001
    def loss(d):
        x,r,p=d
        observed=p.ravel()+r
        signal=x[0][:,0]
        for name,z in zip(names[selected],coef[selected]):
            term=1
            for key in name.split():
                term=term*x[groups.index(key[:-1])][:,int(key[-1])]
            signal=signal+term*z
        return mae(r),mae(observed-signal.clip(0,1)**(1/2.2))
    print('+'.join(missing) or 'complete',list(zip(names[selected].tolist(),coef[selected].round(4).tolist())),np.round([loss(d) for d in data[1:]],4),flush=True)
for k in groups[:4]: experiment([k])
experiment(['shadow','reflection','halo'])
experiment([])
