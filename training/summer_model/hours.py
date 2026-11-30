import pandas as pd, numpy as np, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
GROUPS={"HRRR model":("h_",),"fog grid/movement":("g9_","g7_","fog_move","fog_tot","fog_near"),"fog boxes":("fog_coast","fog_offshore","fog_mbay","fog_hills","fog_clearing"),
 "pressure gradients":("grad",),"inland heat":("_t","dt","tmax","sac_t"),"water temp":("wt_",),"balloon":("marine","inv_9am"),
 "HMB/coastal wind":("KHAF","KSFO_spd","KSFO_nw","KOAK","KSQL","fp_","46026"),"eddy (Watsonville/Monterey)":("KWVI","KMRY"),"season":("doy",)}
def grp(c):
    for g,ps in GROUPS.items():
        if any((c.startswith(p) if not p.startswith("_") and p not in("grad","dt","tmax") else p in c) for p in ps): return g
    return "other"
def load(h):
    df=pd.read_pickle("f9b.pkl" if h==9 else f"f{h}.pkl"); df["month"]=pd.to_datetime(df.date).dt.month
    drop={"date","year","good","month","prev_good"}
    cols=[c for c in df if c not in drop and df[c].dropna().nunique()>=2 and df[c].dtype!=object and not c.startswith(("46012","46042"))]
    return df,cols
def loyo(df,cols,imp=False):
    out=[]; I=[]
    for y in sorted(df.year.unique()):
        tr=df[df.year!=y]; te=df[(df.year==y)&df.month.between(5,8)]
        m=HistGradientBoostingClassifier(max_depth=3,learning_rate=0.05,max_iter=250,l2_regularization=1.0,min_samples_leaf=25,random_state=0).fit(tr[cols],tr.good)
        out.append(te.assign(p=m.predict_proba(te[cols])[:,1]))
        if imp:
            r=permutation_importance(m,te[cols],te.good,n_repeats=5,random_state=0,scoring="neg_log_loss")
            I.append(pd.Series(r.importances_mean,index=cols))
    return pd.concat(out),(pd.concat(I,axis=1).mean(axis=1) if imp else None)
if __name__=="__main__":
    res={}
    for h in (9,10,11,12):
        df,cols=load(h); o,imp=loyo(df,cols,imp=(h in (9,11)))
        good=o[o.good==1].p; tr=np.quantile(good,0.05)
        tg=next(t for t in np.arange(0.5,0.99,0.01) if (o.p>=t).sum()>20 and o[o.p>=t].good.mean()>=0.93)
        st=np.where(o.p<tr,"red",np.where(o.p>=tg,"green","yellow"))
        line=f"{h:>2}:00  right {((o.p>=0.5)==o.good).mean():.0%} | lines red<{tr:.2f} green>={tg:.2f} |"
        for s in ("green","yellow","red"):
            g=o[st==s]; line+=f" {s} {len(g)/len(o):.0%} (good {g.good.mean():.0%})"
        print(line)
        res[h]=(o,imp,cols)
    o=res[11][0]; o["bin"]=pd.cut(o.p,[0,.1,.2,.35,.5,.65,.8,.9,1])
    print("\nAre the percentages honest? (11am)  predicted -> actual")
    print(o.groupby("bin").agg(days=("good","size"),predicted=("p","mean"),actually_good=("good","mean")).round(2).to_string())
    for h in (9,11):
        imp,cols=res[h][1],res[h][2]
        g=imp.groupby([grp(c) for c in imp.index]).sum().sort_values(ascending=False)
        tot=g.clip(lower=0).sum()
        print(f"\nInfluence by group at {h}:00 (share of the model's skill):")
        for k,v in g.items(): print(f"  {k:<28} {max(v,0)/tot:5.0%}")
        print("  top single inputs:", ", ".join(f"{c} {v/tot:.0%}" for c,v in imp.sort_values(ascending=False).head(8).items()))
    pd.to_pickle(res,"res_hours.pkl")
