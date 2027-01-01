"""Pull GEFS-mean (0.5 deg) and GFS (0.25 deg) forecasts as issued, 12Z run, valid 21Z, 0..7 days ahead."""
import sys,os,time,threading,numpy as np,requests,eccodes as ec
from datetime import date,timedelta
from concurrent.futures import ThreadPoolExecutor
GE=["PRMSL:mean sea level","TMP:2 m above ground","RH:2 m above ground","TMAX:2 m above ground","UGRD:10 m above ground","VGRD:10 m above ground",
    "HGT:500 mb","TMP:850 mb","TMP:925 mb","UGRD:925 mb","VGRD:925 mb","TCDC:entire atmosphere"]
GF=["PRMSL:mean sea level","TMP:2 m above ground","UGRD:10 m above ground","VGRD:10 m above ground","HPBL:surface","TMP:925 mb"]
SRC={"ge":(GE,.5,(44,32),(224,246),lambda d,h:f"https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d}/12/atmos/pgrb2ap5/geavg.t12z.pgrb2a.0p50.f{h:03d}"),
     "gf":(GF,.25,(42,34),(232,242),lambda d,h:f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{d}/12/atmos/gfs.t12z.pgrb2.0p25.f{h:03d}")}
loc=threading.local(); SEM=threading.Semaphore(2)
def get(u,rng=None):
    if not hasattr(loc,"s"): loc.s=requests.Session()
    for i in range(5):
        try:
            r=loc.s.get(u,headers={"Range":rng} if rng else {},timeout=40)
            if r.status_code==404: return None
            if r.status_code in(200,206): return r.content
        except requests.RequestException: pass
        time.sleep(1+i)
    raise RuntimeError("failed "+u)
def one(src,d,k):
    F,st,la,lo,url=SRC[src]; u=url(d.strftime("%Y%m%d"),9+24*k)
    ny,nx=int((la[0]-la[1])/st)+1,int((lo[1]-lo[0])/st)+1
    out=np.full((len(F),ny,nx),np.nan,"f4")
    ix=get(u+".idx")
    if ix is None: return out
    L=[x.split(":") for x in ix.decode().strip().split("\n")]
    for i,f in enumerate(F):
        for j,x in enumerate(L):
            if x[3]+":"+x[4]==f:
                end=int(L[j+1][1])-1 if j+1<len(L) else ""
                b=get(u,f"bytes={x[1]}-{end}")
                with SEM:
                    g=ec.codes_new_from_message(b); N=int(360/st)
                    assert ec.codes_get(g,"latitudeOfFirstGridPointInDegrees")==90
                    v=ec.codes_get_values(g).reshape(-1,N); ec.codes_release(g)
                a=int((90-la[0])/st); c=int(lo[0]/st); out[i]=v[a:a+ny,c:c+nx]; break
    return out
if __name__=="__main__":
    src,part,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); lim=int(sys.argv[4]) if len(sys.argv)>4 else 10**9
    days=[x for y in range(2021,2027) for x in [date(y,10,1)+timedelta(i) for i in range(175)] if x<date(2026,12,31)][part::n][:lim]
    def day(d):
        p=f"out/{src}_{d}.npy"
        if os.path.exists(p): return
        a=np.stack([one(src,d,k) for k in range(8)]); np.save(p+".tmp.npy",a); os.replace(p+".tmp.npy",p)
    t=time.time()
    with ThreadPoolExecutor(12) as ex: list(ex.map(day,days))
    print(src,part,len(days),round(time.time()-t,1))
