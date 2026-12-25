from study import *
from net import limit_history

rows,labels,ids = plan(9200,4,600)
assert len(set(labels))==355
assert all(sum(labels==names[i]+'+'+names[j])==16 for i,j in pairs)
assert np.all(np.count_nonzero(rows[labels=='mix26'],axis=1)==26)
# No changes outside the allowed history should alter an input.
h,t = simulate(rows[:8],ids[:8])
for j,n in enumerate(windows):
    early = h.copy()
    early[:,:-n] = -123
    assert np.array_equal(limit_history(extract(h),j),limit_history(extract(early),j))
# Check every parameter actually affects the observed answers in matched trials.
h,t = simulate(rows[:105],ids[:105])
for i,key in enumerate(names):
    assert not np.array_equal(h[1+4*i],h[4+4*i],equal_nan=True),key
print('Passed pair counts, history isolation and 26 individual interventions')
