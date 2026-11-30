import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingRegressor as R, HistGradientBoostingClassifier as C
F=pd.read_pickle("/tmp/nc/F.pkl").copy()
# so-far-today context (only past values within the same day)
F=F.sort_values(["date","h"])
for s in ["46042","46012","KHAF","SF","46026"]:
    F[f"{s}_nwmax"]=F.groupby("date")[f"{s}_nw"].cummax(); F[f"{s}_nwmean"]=F.groupby("date")[f"{s}_nw"].transform(lambda x:x.expanding().mean())
F=F.sort_index()
X=[c for c in F.columns if c not in ("date","t","truth","year") and F[c].notna().mean()>0.2 and F[c].nunique()>1]
Z=["none","light","normal","nuking"]
def zc(v): return 0 if v<16.7 else 1 if v<19 else 2 if v<25 else 3
F["zi"]=F.truth.map(zc)
P=np.zeros((len(F),4)); est=np.zeros(len(F))
kw=dict(max_iter=600,learning_rate=0.04,max_leaf_nodes=31,min_samples_leaf=40,l2_regularization=1.0)
for y in sorted(F.year.unique()):
    tr,te=(F.year!=y).values,(F.year==y).values
    P[te]=C(**kw).fit(F.loc[tr,X],F.loc[tr,"zi"]).predict_proba(F.loc[te,X])
    est[te]=R(**kw).fit(F.loc[tr,X],F.loc[tr,"truth"]).predict(F.loc[te,X])
F["est"]=est; F[[f"p_{z}" for z in Z]]=P; F["p_ride"]=P[:,1:].sum(1)
F.to_pickle("/tmp/nc/oof2.pkl")
buoy=F.year.isin([2021,2022,2023,2026])
for name,m in [("all years",np.ones(len(F),bool)),("years with buoys (like live)",buoy.values)]:
    g=F[m]; top=g[[f"p_{z}" for z in Z]].values.argmax(1)
    print(f"\n{name}: speed err %.1f, ±3 %.0f%% | zone (top pick) right %.0f%%"%((g.est-g.truth).abs().median(),100*((g.est-g.truth).abs()<=3).mean(),100*(top==g.zi).mean()))
    w=g.truth>=16.7; print("  rideable times: zone right %.0f%%"%(100*(top[w.values]==g.zi[w].values).mean()))
