import numpy as np, pandas as pd, warnings, json; warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingClassifier as C
F=pd.read_pickle("/tmp/nc/oof2.pkl")
ST=["46042","46026","KHAF","KOAK","KPAO","KSQL","KMRY","KSFO"]
X=["h","doy"]+[c for c in F.columns if any(c.startswith(s+"_") for s in ST) and F[c].notna().mean()>0.2 and F[c].nunique()>1
     and not c.endswith("_p") and "tr" not in c.split("_")[-1]]
X=[c for c in X if not c.endswith(("_m30",))]
print(len(X),X)
kw=dict(max_iter=600,learning_rate=0.04,max_leaf_nodes=31,min_samples_leaf=40,l2_regularization=1.0)
P=np.zeros((len(F),4))
for y in sorted(F.year.unique()):
    tr,te=(F.year!=y).values,(F.year==y).values
    P[te]=C(**kw).fit(F.loc[tr,X],F.loc[tr,"zi"]).predict_proba(F.loc[te,X])
pr=P[:,1:].sum(1); B=(F.year.isin([2021,2022,2023,2026])).values; t=F.truth.values; zi=F.zi.values
for lo in [0.03,0.05,0.08]: print(f"red p<{lo}: misses {100*(pr[B&(t>=16.7)]<lo).mean():.1f}% · red share {100*(pr[B]<lo).mean():.0f}% · red right {100*(t[B&(pr<lo)]<16.7).mean():.0f}%")
for hi in [0.8,0.85,0.9]: g=B&(pr>=hi); print(f"green p≥{hi}: right {100*(t[g]>=16.7).mean():.0f}% share {100*g.sum()/B.sum():.0f}%")
g=B&(pr>=0.85); Pz=P[g][:,1:]; top=Pz.argmax(1)+1; nb=np.where(top==1,2,np.where(top==3,2,np.where(Pz[:,0]>Pz[:,2],1,3)))
print("zone pair right on green: %.0f%%"%(100*((zi[g]==top)|(zi[g]==nb)).mean()))
json.dump(X,open("/tmp/nc/X_small.json","w"))
