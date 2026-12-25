import base64
from io import BytesIO
from pathlib import Path
import numpy as np
from train import sample, teacher

m = np.load(BytesIO(base64.b64decode(Path('model.b64').read_bytes())))
def predict(x):
    assert x.shape[1]==20
    h = 2*x-1
    for i in range(3):
        h = h@m[f'w{i}']+m[f'b{i}']
        if i<2:
            h = h.clip(0)
    return h/3

def report(a):
    x = a[:,:20]
    pred = predict(x)
    print('full MAE',abs(pred-a[:,20:]).mean()*255)
    print('control, missing MAE floor, change MAE, correct Y direction for |delta Y|>5, count')
    for i in range(20):
        z = x.copy()
        z[:,i] = 1-z[:,i]
        delta = 255*(teacher(z)[:,20:]-a[:,20:])
        inferred = 255*(predict(z)-pred)
        mask = abs(delta[:,0])>5
        print(i,round(abs(delta).mean()/2,4),round(abs(delta-inferred).mean(),4),
              round((delta[mask,0]*inferred[mask,0]>0).mean(),4) if mask.any() else '-',mask.sum())

a = sample(30,2,5000)
assert np.isclose(abs(predict(a[:,:20])-a[:,20:]).mean()*255,6.10407)
report(a)
print('Both incident colors white before intervention')
x = sample(31,2,5000)[:,:20]
x[:,[3,4,8,9]] = 1
report(teacher(x))
