import shared
from multi import render,np,io,base64
import audit_shared as check
shared.w=np.load(io.BytesIO(base64.b64decode(open('shared.b64','rb').read())))
check.predict=shared.predict
for seed in [810,811,812]:
    rows=[]
    for t in range(0,121,10):
        x,_,b,h,_,_,y,obj,s,_=render(seed,t)
        rows.append(np.c_[x,b,h,y,obj,s])
    check.report(seed,np.array(rows))
