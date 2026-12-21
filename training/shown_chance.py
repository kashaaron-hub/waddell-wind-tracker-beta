"""Score the chance the PAGE shows (after the isotonic step), not the raw model chance.

2026-12-21: l2 = 20 looked much better on raw log loss (0.319 -> 0.286) and gained nothing on the
shown chance (0.2925 -> 0.2955). Judge calibration changes here. Needs /tmp/ml/f9_live.pkl (live_table.py).

    python training/shown_chance.py
"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.metrics import log_loss, brier_score_loss
import nested_hp as N
from scoreboard import NOT_LIVE,BAND,base_features,check_live_inputs
df=N.in_season(pd.read_pickle('/tmp/ml/f9_live.pkl')); c=base_features(df,exclude=NOT_LIVE+BAND); check_live_inputs(c,strict=True)
g=df.good.values.astype(int); yr=df.year.values
def ece(p): 
    b=np.minimum((p*10).astype(int),9); return sum(abs(p[b==k].mean()-g[b==k].mean())*(b==k).mean() for k in range(10) if (b==k).any())
S={}
for l2 in (1.,20.):
    P=dict(N.PARAMS,l2_regularization=l2); raw=np.zeros(len(g)); sh=raw.copy()
    for y in set(yr):
        tr=df[yr!=y]; te=yr==y; inn=N.inner_loyo(tr,c,P)
        raw[te]=H(**P).fit(tr[c],tr.good).predict_proba(df.loc[te,c])[:,1]
        sh[te]=IsotonicRegression(out_of_bounds='clip',y_min=.005,y_max=.995).fit(inn,tr.good).predict(raw[te])
    S[l2]=sh
    for n,p in (('raw',raw),('shown on page',sh)): print(f'l2={l2:.0f} {n:14s} log loss {log_loss(g,p):.4f} brier {brier_score_loss(g,p):.4f} avg gap {ece(p):.4f}')
for y in sorted(set(yr)):
    m=yr==y; print(y,'shown log loss %.4f -> %.4f'%tuple(log_loss(g[m],S[k][m],labels=[0,1]) for k in (1.,20.)))
