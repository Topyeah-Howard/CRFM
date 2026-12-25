import numpy as np
from multi import render
for seed,times in [(502,range(121)),(610,range(0,121,6)),(611,range(0,121,6)),(612,range(0,121,6))]:
    rows=[]
    for t in times:
        x,_,b,h,_,_,y,obj,shadow,_=render(seed,t)
        rows.append(np.c_[x,b,h,y,obj,shadow])
    np.save(str(seed),rows)
    print(seed,flush=True)
