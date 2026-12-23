"""The second-opinion design (hybrid.cascade) on the evening and early calls. python training/hybrid_calls.py"""
from hybrid_calls_data import *  # noqa: F401,F403
for n, (c, mk) in todo.items():
    if n not in M: M[n] = member(e[c].values.astype(float), g, yr, mk); pickle.dump(M, open(F, "wb"))
    rep(n, M[n], g, yr)
now = avg([M["ev gb"], M["ev gb vis"]]); ar = lambda ms: (np.mean([m[0] for m in ms], 0), {y: np.mean([m[1][y] for m in ms], 0) for y in ms[0][1]})
now = ar([M["ev gb"], M["ev gb vis"]])
for title, main, sec in (("NEXT-DAY (NDF-2 today = blend)", now, {"l2+forest+linear": ["ev l2", "ev forest", "ev linear"], "forest+linear": ["ev forest", "ev linear"]}),
                         ("NEXT-DAY main = average of all", avg([M[k] for k in ("ev gb", "ev gb vis", "ev l2", "ev forest", "ev linear")]), {}),
                         ("EARLY (today = 5am gb)", M["5am gb"], {"l2+forest+linear": ["5am l2", "5am forest", "5am linear"], "forest+linear+last night": ["5am forest", "5am linear", "ev gb"], "forest+linear": ["5am forest", "5am linear"]}),
                         ("EARLY main = average of all", avg([M[k] for k in ("5am gb", "5am l2", "5am forest", "5am linear")]), {})):
    print("\n" + title); rep("   chance", main, g, yr); B, _ = base_calls(main, g, yr); tell("alone", B, g, yr)
    for n, ms in sec.items():
        for right in (.8, .85, .9): b, s = cascade(main, avg([M[k] for k in ms]), g, yr, right); tell(f"+ {n}, needs {right:.0%}", s, g, yr, b)
