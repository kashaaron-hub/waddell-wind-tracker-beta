import numpy as np,pandas as pd,warnings,sys,pickle; warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingRegressor as R
def oof(tag):
    F=pd.read_pickle(f"nc/F_{tag}.pkl")
    X=[c for c in F.columns if c not in ("date","t","truth","year") and F[c].notna().mean()>0.2 and F[c].nunique()>1]
    est=np.full(len(F),np.nan)
    for y in sorted(F.year.unique()):
        tr,te=F.year!=y,F.year==y
        est[te.values]=R(max_iter=400,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=40,l2_regularization=1.0).fit(F.loc[tr,X],F.loc[tr,"truth"]).predict(F.loc[te,X])
    F["est"]=est; F.to_pickle(f"nc/oof_{tag}.pkl"); return F,X
if __name__=="__main__":
    for tag in sys.argv[1:]:
        F,X=oof(tag); e=(F.est-F.truth).abs()
        print(tag,len(F),F.date.nunique(),'days; median abs err %.2f mean %.2f p90 %.2f; corr %.3f'%(e.median(),e.mean(),e.quantile(.9),np.corrcoef(F.est,F.truth)[0,1]))
        print('  by year median err:',F.assign(e=e).groupby('year').e.median().round(2).to_dict())
        G=F[(F.h>=10)&(F.h<=18)].copy(); G['m']=G.date.str[:7]
        r=G.groupby('m').agg(stored=('truth','median'),est=('est','median'),n=('date','nunique')); r['ratio']=(r.stored/r.est).round(2)
        bad=r[(r.ratio<0.81)|(r.ratio>1.20)]
        print('  months outside 0.81-1.20:',len(bad)); print(bad.round(1).to_string() if len(bad) else '   none')
        print('  ratio range of the rest: %.2f-%.2f'%(r.ratio[(r.ratio>=0.81)&(r.ratio<=1.2)].min(),r.ratio[(r.ratio>=0.81)&(r.ratio<=1.2)].max()))
