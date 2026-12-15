import glob,os,sys,json
import numpy as np
from PIL import Image
from multiprocessing import Pool
def f(p):
    try:
        a=np.asarray(Image.open(p).convert('RGB'))[::3,::3].astype(int)
        R,G,B=a[...,0],a[...,1],a[...,2]
        bg=((abs(R-237)<=2)&(abs(G-237)<=2)&(abs(B-237)<=2)).mean()
        fill=((B>=240)&(R>=200)&(R<=222)&(abs(R-G)<=3)).mean()
        return (os.path.basename(p),a.shape,round(float(bg),4),round(float(fill),4))
    except Exception as e:
        return (os.path.basename(p),None,str(e),0)
if __name__=='__main__':
    ps=sorted(glob.glob(os.path.expanduser('~/mnt/Desktop/*.png')))
    with Pool(os.cpu_count()) as pool: r=pool.map(f,ps,chunksize=4)
    json.dump(r,open('scan.json','w'))
    r=[x for x in r if x[1]]
    r.sort(key=lambda x:-x[2])
    for x in r[:120]: print(x)
