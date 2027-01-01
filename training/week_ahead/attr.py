import numpy as np,pandas as pd
from joblib import Parallel,delayed
from sklearn.metrics import log_loss
import blend as b,ev
d=b.df.dropna(subset=["e_wad"]).copy(); rng=np.random.default_rng(1); E=b.SRC["ECMWF"]; Z=[]
for i in range(3):   # control: ECMWF columns from a random other day, same day out and season
    for e in E: d[f"z{i}_{e}"]=np.nan
    for _,q in d.groupby(["k","year"]): d.loc[q.index,[f"z{i}_{e}" for e in E]]=q[E].values[rng.permutation(len(q))]
B=ev.W+["s1","c1"]; S={"NOAA two":B,"NOAA two + ECMWF":B+E,"ECMWF only":E+["s1","c1"],**{f"NOAA two + scrambled {i}":B+[f"z{i}_{e}" for e in E] for i in range(3)}}
def job(n,k,y):
    q=d[d.k==k]; te=q[q.year==y]; return pd.DataFrame(dict(n=n,D=te.D,t=te.t,k=k,year=y,good=te.good,today=te.today,streak=te.streak,doy=te.doy,p=ev.fitp(q[q.year!=y],te,S[n])))
R=pd.concat(Parallel(4)(delayed(job)(n,k,y) for n in S for k in range(1,8) for y in range(2023,2027)))
g=R.groupby(["n","k"]); print(g.apply(lambda q:log_loss(q.good,q.p.clip(.01,.99))).unstack().round(3).to_string()); print(g.apply(lambda q:((q.p>.5)==q.good).mean()).unstack().round(3).to_string())
P=R.pivot(index=["D","t","k","year","good","today","streak","doy"],columns="n",values="p").reset_index(); P.to_pickle("attr.pkl")
L=lambda p:-(P.good*np.log(p.clip(.01,.99))+(1-P.good)*np.log(1-p.clip(.01,.99))); e=L(P["NOAA two + ECMWF"])-L(P["NOAA two"])
for ks in((1,2),(3,4,5),(6,7)):
    m=P.k.isin(ks); s=pd.DataFrame(dict(e=e[m],b=P.year[m]*100+P.doy[m]//10)).groupby("b").e.agg(["sum","size"]).values; i=np.random.default_rng(0).integers(0,len(s),(3000,len(s))); v=s[i,0].sum(1)/s[i,1].sum(1); print("adding ECMWF, days",ks,round(e[m].mean(),4),np.quantile(v,[.025,.975]).round(4),"by year",e[m].groupby(P.year[m]).mean().round(3).to_dict())
