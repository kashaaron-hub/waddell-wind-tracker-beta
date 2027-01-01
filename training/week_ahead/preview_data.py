import pandas as pd,numpy as np,json,sys
sys.path.insert(0,"/home/user/b_main/backend")
from waddell.engine import surf_estimate
P=pd.read_pickle("a3.pkl"); S=pd.read_pickle("pred.pkl")[["D","k","s_model"]]; T=pd.read_pickle("table.pkl")[["D","k","spd","f_nw_wad","f_p_sfo_sac","f_tx_sac"]]; W=pd.read_pickle("wave_all.pkl"); W["D"]=pd.to_datetime(W.D).astype(P.D.dtype)
m=P.merge(S,on=["D","k"]).merge(T,on=["D","k"]).merge(W[["D","k","HTSGW_waddell","PERPW_waddell","DIRPW_waddell","HTSGW_46012","PERPW_46012","DIRPW_46012"]],on=["D","k"]); m=m[m.groupby("D").k.transform("size")==7]
def surf(h,p,a):   # the live site's own rule, fed the wave forecast at buoy 46012
    e=surf_estimate([{"id":"46012","height_ft":round(h*3.281,1),"period_s":p,"direction_deg":a}]); return [e["low_ft"],e["high_ft"]]
out=[]
for D,d in m.groupby("D"):
    d=d.sort_values("k"); out.append(dict(d=f"{D:%Y-%m-%d}",st=int(d.streak.iloc[0]),p=[round(x*100) for x in d.p],w=[round(x,1) for x in d.s_model],g=[int(x) for x in d.good],a=[round(x,1) for x in d.spd],
      o=[round(float(x),1) for x in d.f_nw_wad],b=[round(float(x),1) for x in d.f_p_sfo_sac],h=[round(x) for x in d.f_tx_sac],sh=[round(x*3.281,1) for x in d.HTSGW_waddell],sp=[round(x) for x in d.PERPW_waddell],sd=[round(x/10)*10 for x in d.DIRPW_waddell],sf=[surf(a,b,c) for a,b,c in zip(d.HTSGW_46012,d.PERPW_46012,d.DIRPW_46012)]))
open("/mnt/project-files/site-mockups/week-tab/weeks.json","w").write("[\n"+",\n".join(json.dumps(x,separators=(",",":")) for x in out)+"\n]\n"); print(len(out),out[300])
