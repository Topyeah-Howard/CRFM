"""Fresh scenes and same-capacity history-only ablation."""
from train import dataset, score, norm, np, StandardScaler, MLPRegressor


def predict(x, last, weights):
    h = (x-weights['xm'])/weights['xs']
    for i in range(3):
        h = h @ weights[f'w{i}'] + weights[f'b{i}']
        if i < 2:
            h = np.tanh(h)
    return last + h*weights['ys'] + weights['ym']


if __name__=='__main__':
    x,t,v,_,_ = dataset(0,160)
    a,b,c,d,vis = dataset(20000,60)
    with np.load('weights.npz') as w:
        full = predict(a,c,w)
    score('constant acceleration',c+d,b,vis)
    score('full',full,b,vis)
    # Retain only projected x,y,Y at each time and their differences.
    mask = np.ones(x.shape[1],bool)
    mask[:3] = False
    for i in range(4):
        mask[5+11*i:13+11*i] = False
    x[:,~mask] = 0
    a[:,~mask] = 0
    xs = StandardScaler().fit(x)
    ys = StandardScaler().fit(t-v)
    net = MLPRegressor(hidden_layer_sizes=(48,32),batch_size=512,random_state=317,
                       learning_rate_init=.002,activation='tanh')
    inputs, answers = xs.transform(x), ys.transform(t-v)
    for _ in range(30):
        net.partial_fit(inputs,answers)
    score('xyY history',c+ys.inverse_transform(net.predict(xs.transform(a))),b,vis)
