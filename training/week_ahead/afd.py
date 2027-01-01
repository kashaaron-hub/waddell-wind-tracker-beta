"""Does the NWS forecasters' discussion, as posted by 7 PM on day D, add to the models at 3-7 days?"""
import re,numpy as np,pandas as pd
from joblib import Parallel,delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
import ev
A=pd.concat([pd.read_csv(f"/home/user/b_data/{y}_afd.csv") for y in range(2021,2027)])
A["ts"]=pd.to_datetime(A.product_id.str[:12],format="%Y%m%d%H%M")-pd.Timedelta(hours=7)
A=A.sort_values("ts"); print("days with text by year",A.groupby([A.ts.dt.year]).ts.apply(lambda s:s.dt.date.nunique()).to_dict())
DAYS="monday tuesday wednesday thursday friday saturday sunday".split()
def sec(t):
    t=re.split(r"\n\.?PREV",t)[0]; m=re.search(r"\n\.(LONG TERM|EXTENDED)[^\n]*",t); cut=re.search(r"\n\.(AVIATION|MARINE|FIRE|BEACHES|CLIMATE)",t)
    body=t[:cut.start()] if cut else t
    return body.lower(),(t[m.start():].split("&&")[0].lower() if m else ""),bool(m)
L={}; B={}
for D in pd.date_range("2021-03-24","2026-09-30"):
    lim=D+pd.Timedelta(hours=19); q=A[(A.ts<=lim)&(A.ts>lim-pd.Timedelta(hours=18))]
    if len(q): L[D]=max((sec(x) for x in q.text),key=lambda s:len(s[1])+.1*len(s[0]))
print("long-range section found",round(np.mean([v[2] for v in L.values()]),2),"of",len(L))
KW=dict(ridge="ridg",trough="trough",low="cutoff|cut-off|upper low|closed low",warm="warm|heat|hot",cool="cool",wind="wind|breez|gust",nw="northwest",offsh="offshore",onsh="onshore",rain="rain|shower|precip",south="southerl|southwest",marine="marine layer|stratus|low cloud",uncertain="uncertain|disagree|spread")
def txt(D,t):
    b,l,_=L[D]; wd=DAYS[t.dayofweek]; s=re.split(r"(?<=[.!?])\s+",re.sub(r"\s+"," ",b)); near=" ".join(x for x in s if wd in x); return near,l
d=pd.read_pickle("pred.pkl"); d=d[(d.k>=1)&d.D.isin(L)].copy().reset_index(drop=True)
T=[txt(D,t) for D,t in zip(d.D,d.t)]; d["near"]=[a for a,b in T]; d["long"]=[b for a,b in T]
for n,r in KW.items(): d["kn_"+n]=d.near.str.count(r).clip(0,3); d["kl_"+n]=d.long.str.count(r).clip(0,5)
K=[c for c in d if c[:3] in("kn_","kl_")]; d["lm"]=np.log(d.p_model/(1-d.p_model)); d["tx"]=["nn "+a+" "+b for a,b in zip(d.near,d.long)]
def job(k,y):
    q=d[d.k==k]; tr,te=q[q.year!=y],q[q.year==y].copy()
    te["kw"]=ev.fitp(tr,te,K+["s1","c1"]); V=TfidfVectorizer(ngram_range=(1,2),min_df=8,sublinear_tf=True,max_features=6000,token_pattern=r"[a-z]{3,}")
    te["tfidf"]=LogisticRegression(C=1,max_iter=500).fit(V.fit_transform(tr.tx),tr.good).predict_proba(V.transform(te.tx))[:,1]
    te["kw_plus"]=ev.fitp(tr,te,ev.W+["s1","c1"]+ev.S[:3]+K)
    rng=np.random.default_rng(k*10+y); Z=q.copy(); Z[K]=Z[K].values[rng.permutation(len(Z))]; te["kw_rand"]=ev.fitp(Z[Z.year!=y],Z[Z.year==y],ev.W+["s1","c1"]+ev.S[:3]+K)
    return te
R=pd.concat(Parallel(4)(delayed(job)(k,y) for k in range(1,8) for y in range(2021,2027)))
C=["p_month","kw","tfidf","p_model","kw_plus","kw_rand"]
for nm,f in(("log loss",lambda q,c:log_loss(q.good,q[c].clip(.01,.99))),("right",lambda q,c:((q[c]>.5)==q.good).mean())):
    print(nm);print(pd.DataFrame({k:{c:f(q,c) for c in C} for k,q in R.groupby("k")}).round(3).to_string())
R["avg_tf"]=(.85*R.p_model+.15*R.tfidf); print("85/15 average",{k:round(log_loss(q.good,q.avg_tf),3) for k,q in R.groupby("k")})
