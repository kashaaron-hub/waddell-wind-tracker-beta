import numpy as np,pandas as pd,eccodes as ec
from datetime import date,timedelta
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool
from pull_ec import get
PT={"46042":(36.785,-122.398),"46012":(37.356,-122.881),"waddell":(37.08,-122.35)}
def one(a):
    d,k=a; u=f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{d:%Y%m%d}/12/wave/gridded/gfswave.t12z.wcoast.0p16.f{9+24*k:03d}.grib2"; ix=get(u+".idx")
    if not ix: return None
    L=[x.split(":") for x in ix.decode().strip().split("\n")]; r=dict(D=d,k=k)
    for j,x in enumerate(L):
        if x[3] in("HTSGW","PERPW","DIRPW"):
            g=ec.codes_new_from_message(get(u,f"bytes={x[1]}-{int(L[j+1][1])-1}")); ec.codes_set(g,"missingValue",9999.); v=ec.codes_get_values(g)
            la=ec.codes_get_array(g,"latitudes"); lo=(ec.codes_get_array(g,"longitudes")+180)%360-180
            for n,(a_,o_) in PT.items():
                q=(la-a_)**2+((lo-o_)*.8)**2; q=np.where(v==9999,9e9,q); r[x[3]+"_"+n]=float(v[int(np.argmin(q))])
            ec.codes_release(g)
    return r
def chunk(c):
    with ThreadPool(8) as t: return [r for r in t.map(one,c) if r]
if __name__=="__main__":
    J=[(date(y,3,26)+timedelta(j),k) for y in range(2021,2027) for j in range(0,188,4) for k in range(1,8)]
    with Pool(4) as p: R=pd.DataFrame(sum(p.map(chunk,[J[i::4] for i in range(4)]),[]))
    R.to_pickle("wave.pkl"); print(len(R),len(J))
    for b in("46042","46012"):
        O=pd.concat([pd.read_csv(f"/home/user/b_data/{y}_{b}.csv") for y in range(2021,2027)]); O["ts"]=pd.to_datetime(O.observed_at,utc=True).dt.tz_localize(None); O=O.dropna(subset=["wave_ft"]).sort_values("ts")
        R["v"]=pd.to_datetime(R.D)+pd.to_timedelta(21+24*R.k,unit="h"); R["v"]=R.v.astype("datetime64[ns]"); O["ts"]=O.ts.astype("datetime64[ns]")
        m=pd.merge_asof(R.sort_values("v"),O[["ts","wave_ft","period_s","wave_dir_deg"]],left_on="v",right_on="ts",direction="nearest",tolerance=pd.Timedelta("70min")).dropna(subset=["wave_ft"])
        m["h"]=m["HTSGW_"+b]*3.281; dd=((m["DIRPW_"+b]-m.wave_dir_deg+180)%360-180).abs(); cl=m.wave_ft.groupby(m.v.dt.month).transform("median")
        z=pd.DataFrame(dict(k=m.k,n=1,height_miss=(m.h-m.wave_ft).abs(),guess_month=(cl-m.wave_ft).abs(),bias=m.h-m.wave_ft,w2ft=(m.h-m.wave_ft).abs()<=2,per2=(m["PERPW_"+b]-m.period_s).abs()<=2,dir30=(dd<=30).where(dd.notna()).astype(float)))
        print(b,z.groupby("k").agg(dict(n="size",height_miss="mean",guess_month="mean",bias="mean",w2ft="mean",per2="mean",dir30="mean")).round(2).T.to_string()," corr",{k:round(q.h.corr(q.wave_ft),2) for k,q in m.groupby("k")})
