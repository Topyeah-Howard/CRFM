"""Contrast a switched track with its same-seed unswitched counterpart."""
from blend import errors,seconds
import csv
import numpy as np

test = np.load('test.npy')
key = {tuple(row[:7]):i for i,row in enumerate(test)}
with open('recovery.csv','w') as out:
    writer = csv.writer(out)
    writer.writerow(['method','switch','seconds','pairs','switched','control','difference'])
    for method,w in [('prior',np.eye(5)[[0,0,1]]),('blend',np.loadtxt('blend.csv',delimiter=','))]:
        e = errors(test,w)
        for col,name,metric in [(2,'reverse',0),(3,'relight',1)]:
            for s in seconds:
                selected = np.where((test[:,col]==1)&(test[:,6]==round(30*s)))[0]
                ctrl = test[selected,:7].copy()
                ctrl[:,col] = 0
                base = [key[tuple(row)] for row in ctrl]
                a,b = e[selected,metric].mean(),e[base,metric].mean()
                if s==-1:
                    np.testing.assert_allclose(a,b)
                writer.writerow([method,name,s,len(base),a,b,a-b])
