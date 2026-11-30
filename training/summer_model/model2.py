import pandas as pd, numpy as np, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingClassifier
df=pd.read_pickle("f9b.pkl"); df["month"]=pd.to_datetime(df.date).dt.month
drop={"date","year","good","month","prev_good"}
allc=[c for c in df if c not in drop and df[c].dropna().nunique()>=2 and df[c].dtype!=object]
BUOY=[c for c in allc if c.startswith(("46012","46042"))]
NEW=[c for c in allc if c.startswith(("h_","g9_","g7_","fog_move","fog_tot","fog_near","KLVK","KSJC","KMOD","KSNS","lvk_","grad_acv","grad_rbl","grad_sfo_sjc","grad_sfo_mod","grad_mry_sns","wt_","fp_","marine","inv_9am"))]
OLD=[c for c in allc if c not in NEW and c not in BUOY]
def run(cols,name,months=(5,8),seed=0,quiet=False):
    out=[]
    for y in sorted(df.year.unique()):
        tr=df[df.year!=y]; te=df[(df.year==y)&df.month.between(*months)]
        m=HistGradientBoostingClassifier(max_depth=3,learning_rate=0.05,max_iter=250,l2_regularization=1.0,min_samples_leaf=25,random_state=seed)
        m.fit(tr[cols],tr.good); out.append(te.assign(p=m.predict_proba(te[cols])[:,1]))
    o=pd.concat(out); o["call"]=o.p>=0.5
    if not quiet:
        print(f"\n{name}  ({len(cols)} inputs)")
        print("  year  right  always-no  caught      go-calls right")
        for y,g in o.groupby("year"):
            gd=g.good.sum(); c=(g.call&(g.good==1)).sum(); n=g.call.sum()
            print(f"  {y}  {(g.call==g.good).mean():4.0%}   {1-g.good.mean():4.0%}     {c:>3}/{gd:<3}     {c}/{n} = {c/max(n,1):.0%}")
        gd=o.good.sum(); c=(o.call&(o.good==1)).sum(); n=o.call.sum()
        print(f"  ALL   {(o.call==o.good).mean():4.0%}   {1-o.good.mean():4.0%}     {c}/{gd} = {c/gd:.0%}  {c}/{n} = {c/max(n,1):.0%}")
    return o
if __name__=="__main__":
    run(OLD,"A. Before: no buoys, old inputs")
    run(OLD+NEW,"B. Backup mode: no buoys + HRRR + fog movement + new stations")
    o=run(OLD+NEW+BUOY,"C. Full: everything incl. buoys")
    o.to_pickle("o_full.pkl")
