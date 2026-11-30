import csv, json, math, os, glob
from datetime import datetime, date, timedelta, timezone
from zoneinfo import ZoneInfo
import numpy as np
PT=ZoneInfo("America/Los_Angeles"); D="/tmp/dat"
def good(v):
    m=v["mph"]; w=len(m); sp=v["span_h"]
    return sum(1 for x in range(w) if 10<=x/w*sp<19 and m[x] is not None and m[x]>=16.7)*(sp*60/w)>=120
H=json.load(open("/tmp/ik/ik_hist.json")); T={k:good(v) for k,v in H.items()}
for k,v in json.load(open("/tmp/ik/ik_truth.json")).items(): T[k]=v["truth"]=="good"
def nw(spd,d,ang=315):
    return None if spd is None or d is None else spd*math.cos(math.radians(d-ang))
def num(x):
    try: return float(x)
    except: return None
def load_asos(y,st):
    p=f"{D}/{y}_{st}.csv"; out=[]
    if not os.path.exists(p): return out
    for r in csv.DictReader(open(p)):
        try: t=datetime.strptime(r["valid"],"%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        except: continue
        out.append((t,num(r["sknt"]),num(r["drct"]),num(r["mslp"]),num(r["tmpf"])))
    return out
def load_buoy(y,b):
    p=f"{D}/{y}_{b}.csv"; out=[]
    if not os.path.exists(p): return out
    for r in csv.DictReader(open(p)):
        out.append((datetime.fromisoformat(r["observed_at"].replace("Z","+00:00")),num(r["speed_kt"]),num(r["direction_deg"])))
    return out
def load_fog(y):
    p=f"{D}/{y}_fog.csv"; out={}
    if not os.path.exists(p): return out
    for r in csv.DictReader(open(p)): out[(r["date"],r["time_pt"])]=r
    return out
def at(series,t,idx,maxage=75):
    best=None
    for row in series:   # series sorted; small enough per-day via bisect
        pass
    return best
import bisect
class S:
    def __init__(s,rows): rows=sorted(rows,key=lambda r:r[0]); s.t=[r[0] for r in rows]; s.r=rows
    def get(s,t,i,maxage=75):
        j=bisect.bisect_right(s.t,t)-1
        while j>=0 and (t-s.t[j]).total_seconds()<=maxage*60:
            v=s.r[j][i]
            if v is not None: return v,s.r[j]
            j-=1
        return None,None
    def maxin(s,t0,t1,i):
        a=bisect.bisect_left(s.t,t0); b=bisect.bisect_right(s.t,t1); vals=[s.r[k][i] for k in range(a,b) if s.r[k][i] is not None]
        return max(vals) if vals else None
def build(years, hour=9):
    rows=[]
    for y in years:
        A={st:S(load_asos(y,st)) for st in ("KHAF","KSFO","KSAC","KMRY","KWVI","KOAK","KSQL")}
        B={b:S(load_buoy(y,b)) for b in ("46012","46042","46026")}
        F=load_fog(y)
        d=date(y,3,1)
        while d<=date(y,9,30):
            k=str(d)
            if k in T:
                t=datetime(d.year,d.month,d.day,hour,0,tzinfo=PT).astimezone(timezone.utc)
                t6=t-timedelta(hours=3)
                f={"date":k,"year":y,"doy":d.timetuple().tm_yday,"good":int(T[k])}
                f["prev_good"]=int(T[str(d-timedelta(1))]) if str(d-timedelta(1)) in T else np.nan
                for st in ("KHAF","KMRY","KWVI","KSFO","KOAK","KSQL"):
                    s,row=A[st].get(t,1,60); dd=row[2] if row else None
                    f[st+"_spd"]=s if s is not None else np.nan
                    f[st+"_nw"]=nw(s,dd) if s is not None and dd is not None else np.nan
                    f[st+"_south"]=float(s is not None and dd is not None and 130<=dd<=220 and s>=5) if s is not None else np.nan
                for b in B:
                    s,row=B[b].get(t,1,90); dd=row[2] if row else None
                    f[b+"_spd"]=s if s is not None else np.nan
                    f[b+"_nw"]=nw(s,dd) if s is not None and dd is not None else np.nan
                p_sfo,_=A["KSFO"].get(t,3,90); p_sac,_=A["KSAC"].get(t,3,90)
                q_sfo,_=A["KSFO"].get(t6,3,90); q_sac,_=A["KSAC"].get(t6,3,90)
                p_mry,_=A["KMRY"].get(t,3,90)
                f["grad"]=p_sfo-p_sac if p_sfo and p_sac else np.nan
                f["grad_trend"]=f["grad"]-(q_sfo-q_sac) if p_sfo and p_sac and q_sfo and q_sac else np.nan
                f["grad_mry"]=p_mry-p_sac if p_mry and p_sac else np.nan
                ts,_=A["KSAC"].get(t,4,90); tf,_=A["KSFO"].get(t,4,90)
                f["sac_t"]=ts if ts else np.nan; f["sac_sfo_dt"]=ts-tf if ts and tf else np.nan
                yd=datetime(d.year,d.month,d.day,tzinfo=PT)-timedelta(1)
                mx=A["KSAC"].maxin((yd+timedelta(hours=12)).astimezone(timezone.utc),(yd+timedelta(hours=19)).astimezone(timezone.utc),4)
                f["sac_tmax_yday"]=mx if mx else np.nan
                for hh in ("07:00","08:00","09:00"):
                    r=F.get((k,hh))
                    for reg in ("coast","offshore","mbay","hills"):
                        f[f"fog_{reg}_{hh[:2]}"]=num(r[reg]) if r and num(r[reg]) is not None else np.nan
                f["fog_clearing"]=f["fog_coast_07"]-f["fog_coast_09"]
                rows.append(f)
            d+=timedelta(1)
    return rows
