import pandas as pd,numpy as np,json
P=pd.read_pickle("a3.pkl"); S=pd.read_pickle("pred.pkl")[["D","k","s_model"]]; T=pd.read_pickle("table.pkl")[["D","k","spd","f_nw_wad","f_p_sfo_sac","f_tx_sac"]]; W=pd.read_pickle("wave_all.pkl"); W["D"]=pd.to_datetime(W.D).astype(P.D.dtype)
m=P.merge(S,on=["D","k"]).merge(T,on=["D","k"]).merge(W[["D","k","HTSGW_waddell","PERPW_waddell","DIRPW_waddell"]],on=["D","k"]); m=m[m.groupby("D").k.transform("size")==7]
out=[]
for D,d in m.groupby("D"):
    d=d.sort_values("k"); out.append(dict(d=f"{D:%Y-%m-%d}",st=int(d.streak.iloc[0]),p=[round(x*100) for x in d.p],w=[round(x,1) for x in d.s_model],g=[int(x) for x in d.good],a=[round(x,1) for x in d.spd],
      o=[round(float(x),1) for x in d.f_nw_wad],b=[round(float(x),1) for x in d.f_p_sfo_sac],h=[round(x) for x in d.f_tx_sac],sh=[round(x*3.281,1) for x in d.HTSGW_waddell],sp=[round(x) for x in d.PERPW_waddell],sd=[round(x/10)*10 for x in d.DIRPW_waddell]))
open("/mnt/project-files/site-mockups/week-tab/weeks.json","w").write("[\n"+",\n".join(json.dumps(x,separators=(",",":")) for x in out)+"\n]\n"); print(len(out),out[300])
X={o["d"]:o for o in out}; f=lambda o,t:next((i+1 for i,p in enumerate(o["p"]) if (p>=50)==t),0)
def show(a,b):
    for D in pd.date_range(a,b):
        o=X.get(f"{D:%Y-%m-%d}")
        if o: print(o["d"],o["st"],o["p"],o["g"],"named",(D+pd.Timedelta(days=f(o,o['st']<0))).strftime("%m-%d") if f(o,o['st']<0) else None)
for a,b in(("2024-07-06","2024-07-16"),("2023-08-16","2023-08-24"),("2026-06-12","2026-06-20"),("2025-06-02","2025-06-08")): print(); show(a,b)
n=0
for o in out:
    if o["st"]>=5 and o["p"]and f(o,False) in(3,4) and o["g"].index(0)+1==f(o,False) if 0 in o["g"] else False: print("run end",o["d"],o["st"],o["p"],o["g"])
print([o["d"] for o in out if min(o["p"])>=60][:12])
