"""Perturb the two winners of blend.py: all three groups in the 9am model; visibility averaged into NDF-2.
    python training/blend_perturb.py 9am | ndf2
"""
import os, sys
mode = sys.argv[1]
os.environ["NOISE"] = "0"
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "blend.py")).read()
exec(compile(src[:src.index("M = {\"base\"")], "blend.py", "exec"))      # same data, member(), avg(), rep()
B = member(C); rep("base", B)
def cols(spec, hrs=None, xx=x):
    r = xx if hrs is None else xx[xx.valid_pt.isin(hrs)]
    b = pd.DataFrame({n: r[r.point.isin(p)].groupby("date")[f].mean() for n, f, p in spec}).add_prefix("q_").reset_index()
    return b
def go(lab, blk):
    global t
    keep = t; t = t.merge(blk, on="date", how="left"); m = member(C + [c for c in blk.columns if c != "date"]); t = keep
    rep(lab, m if mode == "9am" else avg([B, m]))
S3 = sum([W.GROUPS[n] for n in (("pbl", "solar", "vis") if mode == "9am" else ("vis",))], [])
swap = {"waddell_off": "anonuevo_off", "b46012": "b46026", "waddell": "hmb", "hmb": "waddell", "sjc": "modesto", "salinas": "sjc", "sac": "sjc", "modesto": "sac"}
go("as tested", cols(S3))
go("other points", cols([(n, f, sorted({swap[q] for q in p})) for n, f, p in S3]))
go("single points", cols([(n, f, p[:1]) for n, f, p in S3]))
go("hours 13-14", cols(S3, ["13:00", "14:00"])); go("hours 15-16", cols(S3, ["15:00", "16:00"]))
if mode == "9am":
    go("depth+sun, no visibility", cols(W.GROUPS["pbl"] + W.GROUPS["solar"])); go("depth+visibility, no sun", cols(W.GROUPS["pbl"] + W.GROUPS["vis"]))
    go("evening run's values", cols(S3, xx=load("/tmp/datx", "_hrrr_x", "eve")))
    k = cols(S3)
    for s in range(4):
        r = np.random.default_rng(50 + s); z = k[["date"]].copy()
        for j in range(k.shape[1] - 1): z[f"q_r{j}"] = r.normal(size=len(z))
        go(f"control: {k.shape[1]-1} random columns #{s}", z)
