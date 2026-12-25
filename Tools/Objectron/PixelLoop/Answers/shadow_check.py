import numpy as np
from shadow import data
from scipy.special import expit

with np.load('shadow.npz') as w:
    for level in (2,3,4):
        rows = data(20000,40,level)
        x = rows[:,:-2]
        truth = rows[:,-2]>1e-6
        for key,h in [('history',x),('repeat',np.c_[np.tile(x[:,9:12],(1,4)),np.zeros_like(x[:,12:])])]:
            for i in range(2):
                h = np.tanh(h@w[f'w{i}']+w[f'b{i}'])
            pred = expit(h@w['w2']+w['b2']).ravel()>=.5
            print(level,key,'recall FPR',pred[truth].mean(),pred[~truth].mean())
