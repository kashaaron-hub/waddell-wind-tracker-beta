import numpy as np,pandas as pd,warnings,sys
from joblib import Parallel,delayed
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,RidgeCV
from sklearn.ensemble import HistGradientBoostingClassifier as HC,HistGradientBoostingRegressor as HR
from sklearn.metrics import roc_auc_score,log_loss
warnings.filterwarnings("ignore")
df=pd.read_pickle("table.pkl"); df=df[df.today.notna()].copy()
df["s1"]=np.sin(2*np.pi*df.doy/365); df["c1"]=np.cos(2*np.pi*df.doy/365)
W=[c for c in df if c[:2] in("f_","d_")]; S=["today","streak","last5","s1","c1"]
lin=lambda C:make_pipeline(SimpleImputer(),StandardScaler(),LogisticRegression(C=C,max_iter=500))
def fitp(tr,te,cols,y="good"):
    cols=[c for c in cols if tr[c].notna().any()]
    a=lin(.03).fit(tr[cols],tr[y]).predict_proba(te[cols])[:,1]
    b=HC(max_depth=3,learning_rate=.04,max_iter=120,l2_regularization=5,min_samples_leaf=30,random_state=0).fit(tr[cols],tr[y]).predict_proba(te[cols])[:,1]
    return (a+b)/2
def fold(k,y):
    d=df[df.k==k]; tr,te=d[d.year!=y],d[d.year==y].copy()
    m=tr.groupby(tr.t.dt.month).good.mean(); te["p_month"]=te.t.dt.month.map(m)
    te["p_streak"]=lin(.1).fit(tr[S],tr.good).predict_proba(te[S])[:,1]
    te["p_model"]=fitp(tr,te,W+S); te["p_wx"]=fitp(tr,te,W+["s1","c1"])
    rng=np.random.default_rng(y*10+k); q=tr.copy(); q["good"]=rng.permutation(q.good.values); te["p_shuf"]=fitp(q,te,W+S)
    c=[x for x in W+S if tr[x].notna().any()]
    r=(make_pipeline(SimpleImputer(),StandardScaler(),RidgeCV(np.logspace(0,4,9))).fit(tr[c],tr.spd).predict(te[c])+HR(max_depth=3,learning_rate=.04,max_iter=120,min_samples_leaf=30).fit(tr[c],tr.spd).predict(te[c]))/2
    te["s_model"]=r; te["s_month"]=te.t.dt.month.map(tr.groupby(tr.t.dt.month).spd.median())
    return te
if __name__=="__main__":
    R=pd.concat(Parallel(4)(delayed(fold)(k,y) for k in range(8) for y in range(2021,2027))); R.to_pickle("pred.pkl")
    out=[]
    for k,d in R.groupby("k"):
        g=d.good.values; r=dict(k=k,n=len(d))
        B=lambda c:((d[c]-g)**2).mean()
        for c in("month","streak","model","wx","shuf"): r["ll_"+c]=log_loss(g,d["p_"+c].clip(.01,.99)); r["right_"+c]=((d["p_"+c]>=.5)==g).mean()
        r["auc"]=roc_auc_score(g,d.p_model); r["bss"]=1-B("p_model")/B("p_streak")
        # bootstrap by 10-day blocks: model minus streak, log loss
        e=pd.Series(-(g*np.log(d.p_model.clip(.01,.99))+(1-g)*np.log(1-d.p_model.clip(.01,.99)))+(g*np.log(d.p_streak)+(1-g)*np.log(1-d.p_streak)),index=d.index)
        bl=(d.year*100+d.doy//10).values; s=pd.DataFrame(dict(e=e.values,b=bl)).groupby("b").e.agg(["sum","size"]); rng=np.random.default_rng(0); i=rng.integers(0,len(s),(2000,len(s))); v=s["sum"].values[i].sum(1)/s["size"].values[i].sum(1)
        r["dll_hi"]=np.quantile(v,.975); r["dll_lo"]=np.quantile(v,.025)
        r["yrs_better"]=sum(log_loss(x.good,x.p_model,labels=[0,1])<log_loss(x.good,x.p_streak,labels=[0,1]) for _,x in d.groupby("year"))
        r["mae"]=(d.s_model-d.spd).abs().mean(); r["mae_month"]=(d.s_month-d.spd).abs().mean(); r["w5"]=((d.s_model-d.spd).abs()<=5).mean()
        r["good>=.7"]=d.good[d.p_model>=.7].mean(); r["n>=.7"]=(d.p_model>=.7).mean(); r["good<=.2"]=d.good[d.p_model<=.2].mean(); r["n<=.2"]=(d.p_model<=.2).mean()
        out.append(r)
    print(pd.DataFrame(out).round(3).T.to_string())
    for ks in((1,2),(3,4),(5,6,7)):
        d=R[R.k.isin(ks)]; b=pd.cut(d.p_model,[0,.1,.2,.3,.4,.5,.6,.7,.8,.9,1]); print(ks); print(d.groupby(b).agg(said=("p_model","mean"),was=("good","mean"),n=("good","size")).round(2).T.to_string())
