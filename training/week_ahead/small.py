import numpy as np,pandas as pd
from joblib import Parallel,delayed
from sklearn.metrics import log_loss,roc_auc_score
import ev
df=ev.df
SM={"wind only (3)":["f_nw_bod","f_nw_wad","f_nw_sur"],
"pressure only":["f_p_sfo_sac","f_p_off_sac","f_p_acv_mry","f_p_sfo_ton"],
"inland heat only":["f_tx_sac","f_tx_fat","f_tx_rbl","f_heat","f_t850_wad"],
"small10":["f_nw_bod","f_nw_wad","f_gnw_wad","f_p_sfo_sac","f_p_off_sac","f_p_acv_mry","f_tx_sac","f_inv","f_z_ns","f_t850_wad"],
"GEFS":[c for c in ev.W if not c.startswith(("f_g",))],"GFS":[c for c in ev.W if c.startswith("f_g")],"all":ev.W}
def one(n,cols,k):
    d=df[df.k==k]; p=np.zeros(len(d))
    for y in range(2021,2027):
        te=(d.year==y).values; p[te]=ev.fitp(d[~te],d[te],cols+["s1","c1"])
    return n,k,log_loss(d.good,p),((p>.5)==d.good).mean()
R=pd.DataFrame(Parallel(3)(delayed(one)(n,c,k) for n,c in SM.items() for k in range(1,8)),columns=["set","k","ll","right"])
print(R.pivot(index="set",columns="k",values="ll").round(3).to_string()); print(R.pivot(index="set",columns="k",values="right").round(3).to_string())
