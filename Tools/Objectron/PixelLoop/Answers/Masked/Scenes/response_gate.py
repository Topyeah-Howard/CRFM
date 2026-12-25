from stress_response import *

def run(case,seed):
    ds=[scene(a,case,seed+i) for i,a in enumerate(datasets)]
    coef=train(ds[0])
    options=[np.c_[d[1],predict(d,coef)] for d in ds[1:]]
    k=np.argmin([mae(ds[1][3]-p.clip(0,1)**(1/2.2)) for p in options[0].T])
    pred=[o[:,k] for o in options]
    table=bins(ds[1],pred[0])
    gain,_=check(ds[2],pred[1],table)
    _,candidate=check(ds[3],pred[2],table)
    truth=ds[3][2]**(1/2.2)
    base=pred[2].clip(0,1)**(1/2.2)
    final=candidate if gain>.25 else base
    return k,gain,mae(truth-base),mae(truth-final)

if __name__=='__main__':
    for case in ['clean','noise','wrong','extra','noise wrong extra','curve','curve noise wrong extra']:
        rows=np.array([run(case,s) for s in [400,500,600]])
        print(case,'choice',rows[:,0].astype(int),'gain',rows[:,1].round(3),'MAE',rows[:,2:].mean(0).round(4),'final',rows[:,3].round(4),flush=True)
