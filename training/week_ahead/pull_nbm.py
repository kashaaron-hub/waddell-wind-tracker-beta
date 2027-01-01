"""NOAA National Blend (2.5 km) as issued, 12Z, valid 21Z, 1..7 days ahead, nearest grid point."""
import sys,os,time,threading,numpy as np,eccodes as ec
from datetime import date,timedelta
from concurrent.futures import ThreadPoolExecutor
from pull_ec import get
PT=dict(wad=(37.05,-122.38),beach=(37.10,-122.29),bod=(38.3,-123.4),sur=(36.3,-122.1),sfo=(37.62,-122.37),sac=(38.5,-121.5),mod=(37.62,-120.95),fat=(36.8,-119.7),rbl=(40.2,-122.2),sns=(36.66,-121.6),hmb=(37.5,-122.5))
F=[("WIND","10 m above ground",""),("WDIR","10 m above ground",""),("TMP","2 m above ground",""),("TCDC","surface",""),("WIND","10 m above ground","ens std dev")]
SEM=threading.Semaphore(1); IDX={}; IL=threading.Lock()
def dec(b):
    with SEM:
        g=ec.codes_new_from_message(b); v=ec.codes_get_values(g); nx=ec.codes_get(g,"Nx"); assert ec.codes_get(g,"alternativeRowScanning")==1; v=v.reshape(-1,nx).copy(); v[1::2]=v[1::2,::-1]; v=v.ravel(); key=(len(v),ec.codes_get(g,"latitudeOfFirstGridPointInDegrees"),ec.codes_get(g,"longitudeOfFirstGridPointInDegrees"))
        if key not in IDX:
            la=ec.codes_get_array(g,"latitudes"); lo=(ec.codes_get_array(g,"longitudes")+180)%360-180
            IDX[key]=[int(np.argmin((la-a)**2+((lo-o)*.79)**2)) for a,o in PT.values()]
        miss=ec.codes_get(g,"missingValue"); ec.codes_release(g); v=v[IDX[key]].astype("f4"); v[v==miss]=np.nan; return v
def one(d,k):
    u=f"https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.{d:%Y%m%d}/12/core/blend.t12z.core.f{9+24*k:03d}.co.grib2"; out=np.full((len(F),len(PT)),np.nan,"f4"); ix=get(u+".idx")
    if not ix: return out
    L=[x.split(":") for x in ix.decode().strip().split("\n")]
    for i,f in enumerate(F[:3]):
        for j,x in enumerate(L):
            if (x[3],x[4],x[6] if len(x)>6 else "")==f:
                out[i]=dec(get(u,f"bytes={x[1]}-{int(L[j+1][1])-1 if j+1<len(L) else ''}")); break
    return out
def day(d):
    p=f"out_nbm/{d}.npy"
    if os.path.exists(p): return 0
    try: a=np.stack([one(d,k) for k in range(1,8)])
    except Exception as e: print(d,repr(e),flush=True); return 1
    np.save(p+".tmp.npy",a); os.replace(p+".tmp.npy",p); return 0
if __name__=="__main__":
    os.makedirs("out_nbm",exist_ok=True); i,n=int(sys.argv[1]),int(sys.argv[2]); t=time.time()
    days=[date(y,3,24)+timedelta(j) for y in range(2021,2027) for j in range(191)]; days=(days[::2]+days[1::2])[i::n]
    with ThreadPoolExecutor(6) as ex: print("nbm fails",sum(ex.map(day,days)),round(time.time()-t),flush=True)
