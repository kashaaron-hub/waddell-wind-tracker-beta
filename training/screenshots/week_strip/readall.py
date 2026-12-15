import json,os,sys,re,pickle
from datetime import date,timedelta,datetime
sys.path.insert(0,'wwt/training/screenshots')
import read_month as rm
from multiprocessing import Pool
D=os.path.expanduser('~/mnt/Desktop/')
MN={m:i+1 for i,m in enumerate('January February March April May June July August September October November December'.split())}
def month_of(title,sel):
    if title: return f"{title[1]}-{MN[title[0]]:02d}", 'title'
    if sel:
        d=date(int(sel[3]),MN[sel[1]],int(sel[2]))
        if sel[0]=='Sunday':
            e=d+timedelta(days=6); return f"{e.year}-{e.month:02d}", 'sunday'
        return f"{d.year}-{d.month:02d}", 'guess'
    return None,None
def f(x):
    n,b,title,_,sel=x
    m,how=month_of(title,sel)
    if not m: return n,None,None,'no month',{}
    res,note=rm.read(D+n,rm.first_sunday(m))
    return n,m,how,note,res
if __name__=='__main__':
    o=json.load(open('ocr2.json'))
    with Pool(4) as p: out=p.map(f,o,chunksize=2)
    pickle.dump(out,open('reads.pkl','wb'))
    for n,m,how,note,res in sorted(out):
        got=sum(1 for v in res.values() if v.get('mph')); calm=sum(1 for v in res.values() if v.get('calm'))
        print(n[11:33].replace(' ',''),m,how,note,got,calm,len(res))
