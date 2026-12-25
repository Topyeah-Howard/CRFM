"""Compare predictions on identical labels. Route by declared scene mode."""
from multi import dataset,base,mae,np,base64,io
w=np.load(io.BytesIO(base64.b64decode(open('multi.b64','rb').read())))
def solve(x,bounce=None,halo=None):
    p=base(x)
    if bounce is None and halo is None:
        return p
    z=np.zeros_like(p)
    h=2*np.hstack([x,z if bounce is None else bounce,z if halo is None else halo])
    for i in range(3):
        h=h@w[f'w{i}']+w[f'b{i}']
        if i<2: h=h.clip(0)
    return p+h/20

if __name__=='__main__':
    x,alt,b,h,y,r,f,obj,shadow,overlap=dataset(300,24)
    before=base(x)
    assert np.array_equal(before,solve(x))
    for label,truth,p in [('direct',y,solve(x)),('bounce',r,solve(x,b)),('both',f,solve(x,b,h))]:
        for group,m in [('object',obj),('background',~obj),('shadow',obj&shadow)]:
            old=mae(before,truth)
            new=mae(p,truth)
            wins=sum(new[i:i+768][obj[i:i+768]].mean()<old[i:i+768][obj[i:i+768]].mean() for i in range(0,len(x),768)) if group=='object' else '-'
            print(label,group,old[m].mean(),new[m].mean(),'object scene wins',wins)
