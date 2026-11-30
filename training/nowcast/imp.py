import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingClassifier as C
from sklearn.inspection import permutation_importance
F=pd.read_pickle("/tmp/nc/oof2.pkl")
X=[c for c in F.columns if c not in ("date","t","truth","year","zi","est","p_ride") and not c.startswith("p_") and F[c].notna().mean()>0.2 and F[c].nunique()>1]
kw=dict(max_iter=600,learning_rate=0.04,max_leaf_nodes=31,min_samples_leaf=40,l2_regularization=1.0)
tr=F.year.isin([2021,2022,2024,2025]); te=F.year.isin([2023,2026])
m=C(**kw).fit(F.loc[tr,X],F.loc[tr,"zi"])
pi=permutation_importance(m,F.loc[te,X],F.loc[te,"zi"],n_repeats=3,random_state=0,scoring="neg_log_loss")
imp=pd.Series(pi.importances_mean,index=X).sort_values(ascending=False)
print(imp.head(25).round(4).to_string())
imp.to_pickle("/tmp/nc/imp.pkl")
