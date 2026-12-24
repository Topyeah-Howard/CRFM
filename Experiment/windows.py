from longview import run,mp,extract,np
def make(i):
 x,m=run(i,True)
 return np.stack([extract(x[j:j+240],m[j:j+240]) for j in range(0,720,60)])
if __name__=='__main__':
 with mp.Pool(4) as pool:np.save('windows.npy',np.stack(pool.map(make,range(168))))
