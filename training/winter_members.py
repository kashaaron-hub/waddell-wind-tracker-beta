"""Held-out winter members (four models, evening run and 9am run) for train_hybrid.py and winter_check.py."""
import warnings; warnings.filterwarnings("ignore")
from winter import *; from hybrid import member, avg, gb, forest, linear
import pickle
O={}
def st_of(m,y,W,core,miss,green):
    s=np.empty(len(y),object)
    for k in np.unique(W):
        tr=(W!=k)&core; r,g=lead(m[1][k][tr],y[tr],miss,green); q=m[0][W==k]; s[W==k]=np.where(q<r,"red",np.where(q>=g,"green","orange"))
    return s
for kind in ("eve","run9"):
    t,cols,_=data(kind); y,c,W=t.good.values.astype(int),t.core.values,t.winter.values; X=t[cols].values.astype(float)
    M={"gb":member(X,y,W,gb()),"l2":member(X,y,W,gb(l2_regularization=20.)),"forest":member(X,y,W,forest()),"linear":member(X,y,W,lambda: linear())}
    O[kind]=(t[["date","good","winter","core","wfm2_9","wfm2_11","ndf"]],M); print("\n",kind)
    for n,m in {**M,"avg of 4":avg(list(M.values())),"l2+forest+linear":avg([M["l2"],M["forest"],M["linear"]])}.items():
        for miss,gr in ((.1,.75),(.1,.8),(.06,.8)): show(f"{n} miss {miss} green {gr}",st_of(m,y,W,c,miss,gr),y,m[0],c)
if 1:
    a,b=O["eve"],O["run9"]; k=a[0].merge(b[0][["date"]],on="date"); assert len(k)==len(a[0])==len(b[0])
    y,c,W=a[0].good.values.astype(int),a[0].core.values,a[0].winter.values; m=avg([avg(list(a[1].values())),avg(list(b[1].values()))]); print("\nboth runs averaged"); [show(f"miss {x} green {z}",st_of(m,y,W,c,x,z),y,m[0],c) for x,z in ((.1,.75),(.1,.8),(.06,.8))]
pickle.dump(O,open("/tmp/ml/winter_members.pkl","wb"))
