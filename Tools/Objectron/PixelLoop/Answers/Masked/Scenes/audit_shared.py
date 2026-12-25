from relight import features,solve,mae,np,dataset
import io,base64
w=np.load(io.BytesIO(base64.b64decode(open('relight.b64','rb').read())))
def predict(x,b,h):
    a=(features(x,b,h)-w['mu'])/w['sd']
    for i in range(3):
        a=a@w[f'w{i}']+w[f'b{i}']
        if i<2: a=a.clip(0)
    return a/3

def report(name,data):
    d=data.reshape(-1,36)
    x,b,h,y=d[:,:25],d[:,25:28],d[:,28:31],d[:,31:34]
    obj=d[:,34]>0
    old=mae(solve(x,b,h),y)
    new=mae(predict(x,b,h),y)
    print(name,'frames',len(data))
    for e in [old,new]:
        series=e[obj].reshape(len(data),-1).mean(1)
        print('mean peak peak-index count>8 bg',series.mean(),series.max(),series.argmax(),(series>8).sum(),e[~obj].mean())
    for tag,m in [('shadow',d[:,35]>0),('grazing',((x[:,[16,23]]>0)&(x[:,[16,23]]<.15)).any(1)),('halo',h.max(1)>.01)]:
        mask=obj&m
        if mask.any(): print(tag,mask.sum(),old[mask].mean(),new[mask].mean())
    if name==502: assert abs(old[obj].mean()-6.07514449)<1e-5

def run():
    for seed in [502,610,611,612]:
        report(seed,np.load(str(seed)+'.npy'))
    x,_,b,h,_,_,y,obj,shadow,_=dataset(300,24)
    report('static',np.c_[x,b,h,y,obj,shadow].reshape(24,768,36))
