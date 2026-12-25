from multi import render,base,mae,np,io,base64
w=np.load(io.BytesIO(base64.b64decode(open('multi.b64','rb').read())))
def predict(x):
    h=2*x
    for i in range(3):
        h=h@w[f'w{i}']+w[f'b{i}']
        if i<2: h=h.clip(0)
    return base(x[:,:25])+h/20

metrics=[]
for t in range(121):
    x,alt,b,h,y,r,f,obj,shadow,overlap=render(502,t)
    if t==0: fixed=x[:,:11].copy()
    assert np.array_equal(fixed,x[:,:11])
    p=predict(np.c_[x,b,h])
    m=mae(p,f)
    metrics.append([m[obj].mean(),m[~obj].mean(),(obj&shadow).sum()])
print('121 samples at 1 Hz: object MAE, background MAE, cross-shadow point count')
for fn in [np.mean,np.min,np.max]:
    print(fn.__name__,fn(metrics,axis=0))
