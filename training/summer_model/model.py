import pandas as pd, numpy as np, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
df=pd.read_pickle("f9.pkl"); df["month"]=pd.to_datetime(df.date).dt.month
BUOY=[c for c in df if c.startswith(("46012","46042"))]
base=[c for c in df if c not in ("date","year","good","month")]
nob=[c for c in base if c not in BUOY]
def loyo(cols, sel, name, model="hgb"):
    out=[]
    for y in sorted(df.year.unique()):
        tr=df[df.year!=y]; te=df[(df.year==y)&sel(df)]
        if model=="hgb": m=HistGradientBoostingClassifier(max_depth=3,learning_rate=0.05,max_iter=200,l2_regularization=1.0)
        else: m=make_pipeline(SimpleImputer(strategy="median",add_indicator=True),StandardScaler(),LogisticRegression(C=0.3,max_iter=2000))
        m.fit(tr[cols],tr.good); p=m.predict_proba(te[cols])[:,1]
        out.append(te.assign(p=p))
    o=pd.concat(out); o["call"]=o.p>=0.5
    print(f"\n{name}")
    for y,g in o.groupby("year"):
        acc=(g.call==g.good).mean(); base_=1-g.good.mean(); caught=(g.call&(g.good==1)).sum()
        fa=(g.call&(g.good==0)).sum()
        print(f" {y}: {len(g)} days, {g.good.sum()} good | right {acc:.0%} (always-no {base_:.0%}) | caught {caught}/{g.good.sum()} | false go {fa}")
    acc=(o.call==o.good).mean(); print(f" ALL: right {acc:.0%}, always-no {1-o.good.mean():.0%}")
    return o
peak=lambda d:d.month.between(5,8)
o1=loyo(nob,peak,"No-buoy model, 9am, May-Aug (trained on other years)")
o2=loyo(nob,peak,"No-buoy logistic","lr")
o3=loyo(base,peak,"With buoys where available")
o1.to_pickle("o_nob.pkl")
