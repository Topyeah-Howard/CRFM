import base64,io,numpy as np
import camera as c
c.w=np.load(io.BytesIO(base64.b64decode(open('camera.b64','rb').read())))
for mode in [2,3]:
    gaps=[]
    errors=[]
    for t in range(121):
        a,y=c.frame(136,t,-1)
        b,z=c.frame(136,t,mode)
        assert np.array_equal(a[...,[0,2,3]],b[...,[0,2,3]])
        targets=c.yuv(np.stack([y,z]))
        gaps.append(abs(targets[0]-targets[1]).mean()*127.5)
        errors.append(abs(c.yuv(c.predict(np.stack([a,b])))-targets).mean()*255)
    print(mode,'paired center-only MAE floor',np.mean(gaps),'ray-aware MAE',np.mean(errors))
