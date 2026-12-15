"""Froude-number features for the 9am table (queue item 1).

Supercritical flow past a cape is set by Fr = U / sqrt(g' h), with U the upstream
flow, h the marine-layer depth and g' the reduced gravity across the inversion.
The published threshold for flow separating / accelerating past a cape is Fr ~ 0.5-1,
and Ano Nuevo is a named cape in that literature. The model holds marine-layer depth
and NW wind as separate inputs with no ratio between them.

g' is NOT available live (inv_9am comes from a private sounding and is in
train_shadow.NOT_LIVE), so the shipped variant uses a nominal g' = 0.34 m/s^2
(10 K across the inversion at 290 K). With g' fixed, Fr is a monotone function of
U / sqrt(h) -- still a new *quantity*, a ratio against depth, which is the point.

All columns are fixed arithmetic on the day's own inputs, so they are safe as a
plain --add under the 2026-12-14 harness rule (no transform fitted across days).

    python training/froude.py --table /tmp/ml/f9_lag2.pkl --out /tmp/ml/f9_fr.pkl
"""
import argparse

import numpy as np
import pandas as pd

G = 9.81
GPRIME_NOMINAL = 0.34   # 10 K across the inversion at 290 K
KT = 0.514444           # knots -> m/s   (HRRR wind columns are knots)
FT = 0.3048             # feet -> metres


def add_froude(df, u_col="h_waddell_off_nw", prefix="fr"):
    """Add Fr, the plain wind/depth ratio and the 0.5-1 band indicator for one U column."""
    u = df[u_col].astype(float) * KT                       # m/s
    h = df["marine_layer_ft"].astype(float) * FT           # m
    h = h.where(h > 1.0)                                   # a 10 ft 'depth' is a no-marine-layer flag, not a depth
    fr = u / np.sqrt(GPRIME_NOMINAL * h)
    df[f"{prefix}"] = fr
    df[f"{prefix}_ratio"] = u / h                          # plain wind/depth ratio
    df[f"{prefix}_band"] = ((fr >= 0.5) & (fr <= 1.0)).astype(float).where(fr.notna())
    return df


def add_froude_gprime(df, u_col="h_waddell_off_nw", prefix="frg"):
    """Screening-only variant using the measured inversion strength for g'.

    inv_9am is in degrees F; convert the jump to K and take g' = g dtheta / theta.
    Not live -- for screening against the nominal-g' version only.
    """
    u = df[u_col].astype(float) * KT
    h = (df["marine_layer_ft"].astype(float) * FT).where(lambda s: s > 1.0)
    dtheta = (df["inv_9am"].astype(float) / 1.8).clip(lower=0.5)   # F -> K, floor at a weak inversion
    gp = G * dtheta / 290.0
    fr = u / np.sqrt(gp * h)
    df[f"{prefix}"] = fr
    df[f"{prefix}_band"] = ((fr >= 0.5) & (fr <= 1.0)).astype(float).where(fr.notna())
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--u-col", default="h_waddell_off_nw")
    a = ap.parse_args()
    df = pd.read_pickle(a.table)
    df = add_froude(df, a.u_col)
    df = add_froude(df, "h_anonuevo_off_nw", prefix="fran")
    df = add_froude(df, "h_fc_nw_mean", prefix="frfc")
    df = add_froude_gprime(df, a.u_col)
    df.to_pickle(a.out)
    cols = [c for c in df.columns if c.startswith(("fr", "fran", "frfc", "frg"))]
    print(df[cols].describe().round(3).to_string())
    print("written", a.out)


if __name__ == "__main__":
    main()

# NOTE (2026-12-15): write ONE variant per table. Leaving the other Froude columns in the
# table puts them in the scoreboard baseline, which makes the comparison meaningless --
# this was caught after a first run reported a false PASS.
