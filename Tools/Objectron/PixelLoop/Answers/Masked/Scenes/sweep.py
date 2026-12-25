from scenes import *
m=np.load('model.npz')
def predict(x):
    h=2*x-1
    for i in range(3):
        h=h@m[f'w{i}']+m[f'b{i}']
        if i<2:
            h=h.clip(0)
    return h/3

print('Shared conditions: object, surroundings, noisy object, darkest visibility subset, subset count')
for name in names:
    x,y,noisy,obj=[np.concatenate(a) for a in zip(*(sample(name,10000*names.index(name)+300+i,512,11*i) for i in range(8)))]
    pred=predict(x)
    err=abs(pred-y)*255
    dark=(x[:,15]+x[:,22])<.7
    print(name,np.round([err[obj].mean(),err[~obj].mean(),255*abs(pred[obj]-noisy[obj]).mean(),err[dark].mean() if dark.any() else np.nan],3),dark.sum())
errors=[]
for t in range(121):
    x,y,_,obj=sample('chair',60400,256,t)
    errors.append(255*abs(predict(x)[obj]-y[obj]).mean())
print('chair 120 s at 1 Hz, mean/min/max',np.mean(errors),min(errors),max(errors))
