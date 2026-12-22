"""Read-out written in labelbox_blind.py before the read: NB3+atlas minus v4, paired by frame. Refuses before 60 rows. --selftest uses made-up answers."""
import sys, os, json, numpy as np, pandas as pd
from scipy.stats import wilcoxon
B = os.path.dirname(os.path.abspath(__file__)); W = f"{B}/work"; ST = "--selftest" in sys.argv; K = pd.read_csv(f"{W}/key_map.csv"); PRE = {"v4": np.load(f"{W}/v4_30_v2_side.npy"), "nb3_atlas": np.load(f"{W}/nb3_30.npy")}
if not ST:
    miss = [g for g in K.global_key if not os.path.exists(f"{W}/export/{g}.npz")]
    if miss: sys.exit(f"read not finished: {60 - len(miss)} of 60 exported")
R = []; rng = np.random.default_rng(1)
for r in K.itertuples():
    p = PRE[r.method][r.idx].copy()
    for c in np.unique(p):
        if c and (p == c).sum() < 20: p[p == c] = 0  # too small, was never uploaded
    if ST: m, rate, prob = p.copy(), int(rng.integers(1, 6)), []; m[:256] = 0
    else: z = np.load(f"{W}/export/{r.global_key}.npz"); m, rate, prob = z["mask"], int(z["rating"]), list(z["problems"])
    v = p > 0; R.append(dict(idx=r.idx, method=r.method, rating=rate, changed=float((m[v] != p[v]).mean()), renamed=float(((m[v] != p[v]) & (m[v] > 0)).mean()), erased=float((m[v] == 0).mean()), added=float(((m > 0) & ~v).sum() / v.sum()), problems=prob))
d = pd.DataFrame(R); assert len(d) == 60 and (d.rating >= 1).all(); ix = np.random.default_rng(0).integers(0, 30, (5000, 30)); out = {"n_frames": 30, "selftest": ST}
for k in ("rating", "changed", "renamed", "erased", "added"):
    t = d.pivot(index="idx", columns="method", values=k); x = (t.nb3_atlas - t.v4).to_numpy(float); out[k] = {"v4": round(float(t.v4.mean()), 3), "nb3_atlas": round(float(t.nb3_atlas.mean()), 3), "nb3_minus_v4": [round(float(q), 3) for q in (x.mean(), *np.percentile(x[ix].mean(1), [2.5, 97.5]))]}
    if k == "rating": out[k]["wilcoxon_p"] = round(float(wilcoxon(x).pvalue), 4) if (x != 0).any() else 1.0
out["problems"] = {m: pd.Series([q for l in g.problems for q in l]).value_counts().to_dict() for m, g in d.groupby("method")}
out["nb3_preferred"] = bool(out["rating"]["nb3_minus_v4"][1] > 0 and out["changed"]["nb3_minus_v4"][0] <= 0); print(json.dumps(out, indent=1))
if not ST: json.dump(out, open(f"{B}/result_blind.json", "w"), indent=1); d.drop(columns="problems").to_csv(f"{W}/rows_blind.csv", index=False)
