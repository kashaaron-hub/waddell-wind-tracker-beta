import pandas as pd
from multiprocessing import Pool
import wavepull as w
if __name__=="__main__":
    P=pd.read_pickle("attr.pkl"); J=[(d.date(),k) for d in sorted(P.D.unique()) for k in range(1,8)]
    with Pool(4) as p: R=pd.DataFrame(sum(p.map(w.chunk,[J[i::4] for i in range(4)]),[]))
    R.to_pickle("wave_all.pkl"); print(len(R),len(J),R.isna().sum().sum())
