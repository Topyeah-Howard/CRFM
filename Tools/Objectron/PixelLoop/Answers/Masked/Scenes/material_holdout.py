from material import inputs,convert,err,np,yuv,base64,io,encode
from multi import render
w=np.load(io.BytesIO(base64.b64decode(open('material.b64','rb').read())))
def infer(a):
    z=encode(a)
    for i in range(3):
        z=z@w[f'w{i}']+w[f'b{i}']
        if i<2: z=z.clip(0)
    return convert((z.reshape(-1,3)/3).clip(0,1))
frames=[]
for t in range(0,121,10):
    x,_,b,h,_,_,_,obj,_,_=render(913,t)
    frames.append(np.c_[x,b,h][obj])
for i in range(4):
    a,y,s=inputs(np.vstack(frames),i,913+i)
    if i==0: assert np.array_equal(encode(a),encode(s))
    e=err(infer(a),yuv(y))
    print(i,e.mean(),e.reshape(-1,512).mean(1).max(),err(infer(s),yuv(y)).mean())
