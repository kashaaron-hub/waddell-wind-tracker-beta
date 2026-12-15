import json,os,sys
sys.path.insert(0,'wwt/training/screenshots')
import numpy as np
from PIL import Image
from multiprocessing import Pool
import read_month as rm
D=os.path.expanduser('~/mnt/Desktop/')
def f(n):
    a=np.asarray(Image.open(D+n).convert('RGB')).astype(int)
    b=rm.find_grid(a,step=4)
    return n,b
if __name__=='__main__':
    r=json.load(open('scan.json'))
    c=[x[0] for x in r if x[1] and x[1][0]==745 and x[2]>0.04 and x[3]>0.002]
    print(len(c))
    with Pool(4) as p: out=p.map(f,c,chunksize=2)
    json.dump(out,open('grid.json','w'))
    from collections import Counter
    print(Counter(str(b) for n,b in out).most_common(20))
    print([n for n,b in out if b is None])
