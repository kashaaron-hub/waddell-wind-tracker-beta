"""ECMWF open data as issued (12Z run), valid 00Z (5 PM PDT), 0..7 days ahead, 2023-03 on."""
import sys,os,time,json,random,threading,numpy as np,requests,eccodes as ec
from datetime import date,timedelta
from concurrent.futures import ThreadPoolExecutor
F=[("msl",None),("10u",None),("10v",None),("2t",None),("t","850"),("t","925"),("gh","500"),("u","925"),("v","925")]
LA=np.arange(44,31.9,-.5); LO=np.arange(224,246.1,.5)
AWS=os.environ.get("AWS"); loc=threading.local(); SEM=threading.Semaphore(3)
def get(u,rng=None):
    if not hasattr(loc,"s"): loc.s=requests.Session()
    for i in range(14):
        try:
            r=loc.s.get(u,headers={"Range":rng} if rng else {},timeout=40)
            if r.status_code==404: return None
            if r.status_code in(200,206): return r.content
        except requests.RequestException: pass
        time.sleep(random.uniform(.5,1)*min(20,1.6**i))
    raise RuntimeError("failed "+u)
def one(d,k):
    s=d.strftime("%Y%m%d"); h=12+24*k; B=("https://storage.googleapis.com/ecmwf-open-data/" if d.year>=2024 and not AWS else "https://ecmwf-forecasts.s3.amazonaws.com/")+s+"/12z/"
    out=np.full((len(F),len(LA),len(LO)),np.nan,"f4")
    for v in (["ifs/0p25","0p4-beta"] if d>=date(2024,2,1) else ["0p4-beta"]):
        u=f"{B}{v}/oper/{s}120000-{h}h-oper-fc"; ix=get(u+".index")
        if ix: break
    if not ix: return out
    L=[json.loads(x) for x in ix.decode().strip().split("\n")]
    for i,(p,l) in enumerate(F):
        for x in L:
            if x["param"]==p and x.get("levelist")==l:
                b=get(u+".grib2",f"bytes={x['_offset']}-{x['_offset']+x['_length']-1}")
                if b is None: break
                with SEM:
                    g=ec.codes_new_from_message(b); ni=ec.codes_get(g,"Ni"); lo0=ec.codes_get(g,"longitudeOfFirstGridPointInDegrees"); v=ec.codes_get_values(g).reshape(-1,ni); ec.codes_release(g)
                st=360/ni; a=np.rint((90-LA)/st).astype(int); c=np.rint(((LO-lo0)%360)/st).astype(int); out[i]=v[np.ix_(a,c)]; break
    return out
def day(d):
    p=f"out_ec/{d}.npy"
    if os.path.exists(p): return 0
    try: a=np.stack([one(d,k) for k in range(8)])
    except RuntimeError as e: print(e,flush=True); return 1
    np.save(p+".tmp.npy",a); os.replace(p+".tmp.npy",p); return 0
if __name__=="__main__":
    os.makedirs("out_ec",exist_ok=True); i,n=int(sys.argv[1]),int(sys.argv[2])
    days=[x for y in range(2022,2027) for x in [date(y,10,1)+timedelta(i) for i in range(175)] if date(2023,1,20)<=x<date(2026,12,31)]; days=[x for x in days if (x.year==2023)==bool(AWS)][i::n]
    if len(sys.argv)>3: days=days[:int(sys.argv[3])]
    t=time.time()
    with ThreadPoolExecutor(10) as ex: print("fails",sum(ex.map(day,days)),round(time.time()-t))
