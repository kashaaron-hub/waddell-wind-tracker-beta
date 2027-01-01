"""Which training set-up to ship for Apr-Sep, and can a start time be given for the named day?"""
import numpy as np,pandas as pd,json
from joblib import Parallel,delayed
from sklearn.metrics import log_loss
import ev
d=pd.read_pickle("/mnt/project-files/week-ahead/inputs_all_sources.pkl"); E=[c for c in d if c.startswith("e_")]; B=ev.W+["s1","c1"]
def job(k,y):
    q=d[d.k==k]; te=q[q.year==y].copy(); tr=q[q.year!=y]; r=te[["D","t","k","year","good"]].copy(); r["noaa"]=ev.fitp(tr,te,B)
    r["all6"]=ev.fitp(tr,te,B+E); h=te.e_wad.notna()
    if y>=2023: r["ec4"]=ev.fitp(tr[tr.year>=2023],te,B+E)
    return r
R=pd.concat(Parallel(4)(delayed(job)(k,y) for k in range(1,8) for y in range(2021,2027))); R.to_pickle("ship.pkl")
Q=R[R.year>=2023].dropna()
for c in("noaa","all6","ec4"): g=Q.groupby("k"); print(c,g.apply(lambda q:log_loss(q.good,q[c].clip(.01,.99))).round(3).tolist(),"right",g.apply(lambda q:((q[c]>.5)==q.good).mean()).round(3).tolist())
# start time: first half hour at/above 16.7 mph, 10:00 on
T={}
for f in("ikitesurf_bluff_2021_2025.json","ikitesurf_bluff_2026.json"):
    for D,v in json.load(open("/home/user/b_truth/"+f)).items():
        m=v.get("mph")
        if not m: continue
        w,sp=len(m),v.get("span_h",24.); n=max(1,round(.5/(sp/w))); ok=[(x or 0)>=16.7 for x in m]
        s=next((i/w*sp for i in range(w) if 10<=i/w*sp<19 and i+n<=w and sum(ok[i:i+n])>=.8*n),None)
        if s: T[pd.Timestamp(D)]=s
d["st"]=d.t.map(T); g=d[(d.good==1)&d.st.notna()].copy(); u=g.drop_duplicates("t"); print("start quantiles",u.st.quantile([.1,.25,.5,.75,.9]).round(1).tolist(),"by month",u.groupby(u.t.dt.month).st.median().round(1).to_dict())
from sklearn.ensemble import HistGradientBoostingRegressor as HR
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
for k in(1,3,5,7):
    q=g[g.k==k]; o=[]
    for y in range(2021,2027):
        tr,te=q[q.year!=y],q[q.year==y]; c=B+E
        p=(make_pipeline(SimpleImputer(),StandardScaler(),RidgeCV(np.logspace(1,5,9))).fit(tr[c],tr.st).predict(te[c])+HR(loss="absolute_error",max_depth=3,learning_rate=.04,max_iter=100,min_samples_leaf=30).fit(tr[c],tr.st).predict(te[c]))/2
        b=te.t.dt.month.map(tr.groupby(tr.t.dt.month).st.median()); o.append(pd.DataFrame(dict(m=(p-te.st).abs(),b=(b-te.st).abs(),c=(te.st-tr.st.median()).abs())))
    o=pd.concat(o); print("start time, days out",k,"n",len(o),"avg miss h: model",round(o.m.mean(),2),"month",round(o.b.mean(),2),"const",round(o.c.mean(),2),"within 1h",(o.m<=1).mean().round(2),(o.b<=1).mean().round(2),"within 2h",(o.m<=2).mean().round(2),(o.b<=2).mean().round(2))
