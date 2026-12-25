import numpy as np
from learn_pair import features,encode,decode,example
for seed in range(90000,90020):
    q,n,t = example(seed)
    x = features(q,n)
    np.testing.assert_allclose(features(q[::-1],n[::-1]),x,atol=1e-10)
    y = encode(t,x)
    np.testing.assert_allclose(encode(t[::-1],x),y)
    a = decode(y,x)
    assert np.allclose(t,a) or np.allclose(t[::-1],a)
print('20 permutation and round-trip tests passed')
