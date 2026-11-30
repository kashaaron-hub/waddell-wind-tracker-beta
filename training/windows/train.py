import numpy as np, pandas as pd, warnings, json; warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingClassifier as C
T=pd.read_pickle("/tmp/win/T.pkl")
NC=pd.read_pickle("/tmp/nc/oof2.pkl")
Xs=json.load(open("/tmp/nc/X_small.json"))
def calltable(h):
    if h<=12:
        f=pd.read_pickle({9:"/tmp/ml/f9b.pkl",10:"/tmp/ml/f10.pkl",11:"/tmp/ml/f11.pkl",12:"/tmp/ml/f12.pkl"}[h])
    else:
        f=pd.read_pickle("/tmp/ml/f12.pkl")            # morning context (HRRR, fog, balloon) ...
        live=NC[NC.h==h][["date"]+Xs].rename(columns={c:"now_"+c for c in Xs})   # ... plus live stations at the call
        f=f.merge(live,on="date",how="inner")
    return f.merge(T,on="date",how="inner")
WINS=["midday","afternoon","evening"]
CALLS={9:WINS,10:WINS,11:WINS,12:WINS,15:["afternoon","evening"],17:["evening"]}
kw=dict(max_depth=4,learning_rate=0.05,max_iter=300,l2_regularization=1.0,min_samples_leaf=25)
res={}; oofs={}
for h,wins in CALLS.items():
    d=calltable(h); d["month"]=pd.to_datetime(d.date).dt.month; d=d[d.month.between(4,9)]
    X=[c for c in d.columns if c not in ["date","year","good","month","prev_good"]+WINS+[w+"_mph" for w in WINS] and d[c].dtype!=object and d[c].notna().mean()>0.2 and d[c].nunique()>1]
    for w in wins:
        e=d[d[w].notna()].copy(); P=np.zeros((len(e),4))
        for y in sorted(e.year.unique()):
            tr,te=(e.year!=y).values,(e.year==y).values
            m=C(**kw).fit(e.loc[tr,X],e.loc[tr,w].astype(int)); pr=m.predict_proba(e.loc[te,X])
            P[np.ix_(te,m.classes_.astype(int))]=pr
        e[["p0","p1","p2","p3"]]=P; oofs[(h,w)]=e[["date","year",w,"p0","p1","p2","p3"]]
        z=e[w].astype(int).values; pr=1-P[:,0]; ride=z>=1
        lo=np.quantile(pr[ride],0.05)                          # red threshold: miss 5% of rideable windows
        hi=next((t for t in np.arange(0.5,0.99,0.01) if (z[pr>=t]>=1).mean()>=0.9),0.99)
        top=P[:,1:].argmax(1)+1; Pz=P[:,1:]
        nb=np.where(top==1,2,np.where(top==3,2,np.where(Pz[:,0]>Pz[:,2],1,3)))
        g=pr>=hi
        res[(h,w)]=dict(n=len(e),rideable=ride.mean(),red_share=(pr<lo).mean(),red_right=(z[pr<lo]==0).mean(),
                       green_share=g.mean(),zone_top=(z[g]==top[g]).mean(),zone_pair=((z[g]==top[g])|(z[g]==nb[g])).mean(),
                       yellow_good=(z[(pr>=lo)&(pr<hi)]>=1).mean())
pd.to_pickle(oofs,"/tmp/win/oofs.pkl")
print("call  window     days  rideable | red share/right (misses 5%) | green share (90% right) | zone on green: top / pair | yellow good")
for (h,w),r in res.items():
    print(f"{h:>4}  {w:9} {r['n']:5}   {r['rideable']:.0%}   |   {r['red_share']:.0%} / {r['red_right']:.0%}   |   {r['green_share']:.0%}   |   {r['zone_top']:.0%} / {r['zone_pair']:.0%}   |  {r['yellow_good']:.0%}")
