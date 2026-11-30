import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingRegressor as R, HistGradientBoostingClassifier as C
F=pd.read_pickle("/tmp/nc/F.pkl")
X_cols=[c for c in F.columns if c not in ("date","t","truth","year") and F[c].notna().mean()>0.2]
X_cols=[c for c in X_cols if F[c].nunique()>1]
F["ride"]=(F.truth>=16.7).astype(int)
oof_r=np.full(len(F),np.nan); oof_p=np.full(len(F),np.nan)
for y in sorted(F.year.unique()):
    tr,te=F.year!=y,F.year==y
    r=R(max_iter=500,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=40,l2_regularization=1.0).fit(F.loc[tr,X_cols],F.loc[tr,"truth"])
    c=C(max_iter=500,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=40,l2_regularization=1.0).fit(F.loc[tr,X_cols],F.loc[tr,"ride"])
    oof_r[te]=r.predict(F.loc[te,X_cols]); oof_p[te]=c.predict_proba(F.loc[te,X_cols])[:,1]
F["est"]=oof_r; F["p"]=oof_p; F.to_pickle("/tmp/nc/oof.pkl")
TH=[(16.7,"light"),(19,"normal"),(25,"nuking")]
def zc(v):
    c="none"
    for t,n in TH:
        if v>=t: c=n
    return c
F["tz"]=F.truth.map(zc); F["ez"]=F.est.map(zc); F["err"]=F.est-F.truth
print("features",len(X_cols))
print("year  typical err  within±3  zone right  (old estimate: 3.2–4.6 / 33–48% / 59–70%)")
for y,g in F.groupby("year"): print(y,"%.1f"%g.err.abs().median(),"%.0f%%"%(100*(g.err.abs()<=3).mean()),"%.0f%%"%(100*(g.tz==g.ez).mean()))
W=F[F.truth>=14]; print("windy (Bluff≥14): err %.1f, ±3 %.0f%%, zone right %.0f%%, bias %+.1f"%(W.err.abs().median(),100*(W.err.abs()<=3).mean(),100*(W.tz==W.ez).mean(),W.err.median()))
print(pd.crosstab(F.tz,F.ez,normalize="index").reindex(index=["none","light","normal","nuking"],columns=["none","light","normal","nuking"]).mul(100).round(0).to_string())
# three-state on rideable
ride=F.ride==1
for lo in [0.05,0.1,0.15,0.2,0.25,0.3]:
    print(f"red if p<{lo}: misses {100*(F[ride].p<lo).mean():.1f}% of rideable, red share {100*(F.p<lo).mean():.0f}%")
for hi in [0.6,0.7,0.8,0.85,0.9]:
    g=F[F.p>=hi]; print(f"green if p≥{hi}: {100*g.ride.mean():.0f}% right, share {100*len(g)/len(F):.0f}%")
