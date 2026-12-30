"""Same scoring on the validation studies that were NOT from patients in the swap test sample that suggested the mixed version (no CTO among them). Exploratory, not part of the rule. Validation: merged model A with mixed masks (M: new for the crops, old for the full views) against old masks (A), new masks (N) and v19.2 (prereg_mixed_masks.md)."""
import json, multiprocessing as mp, sys
from pathlib import Path
sys.dont_write_bytecode = True; H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parents[1] / "jepa_v21_seg"))
import numpy as np, pandas as pd, score_v21 as S
G = S.ST / "merge_v1"; nb = int(sys.argv[1]); f = G / "N_full_predictions.parquet"; fm = G / "why_masks/mixed_full_predictions.parquet"; q = pd.concat([pd.read_parquet(p) for p in sorted((G / "why_masks/mixed_parts").glob("*.parquet"))]); assert len(q) == 4647 and not q.index.duplicated().any(); q.to_parquet(fm)
S.REGISTRY["A"] = {"val": (G / "A_full_predictions.parquet", None)}; S.REGISTRY["N"] = {"val": (f, None)}; S.REGISTRY["M"] = {"val": (fm, None)}; M = ["v19", "A", "N", "M"]; C = S.build("val", M); n = len(C["uids"]); assert n == 4647
SD = dict(T2_r17_imaged=.00395, T3_ffr_auroc=.0525, T3_ffr_r=.0736, T4_ifr_auroc=.0231, T4_ifr_r=.0447, cto_auprc_macro=.0132, cto_auprc_micro=.0126, calcif_auprc_macro=.00945, calcif_auprc_micro=.00716); WT = {k: .5 if "auprc" in k else 1. for k in SD}; BR = ["D1", "D2", "om1", "om2", "bx", "pda", "posterolateral"]
pl = C["pl"].reset_index(drop=True); pid = C["pid"]; up = np.unique(pid); wh = {a: np.flatnonzero(pid == a) for a in up}; rows = {}
for i, x in enumerate(pl.row.to_numpy()): rows.setdefault(int(x), []).append(i)
seen = set(pd.read_parquet(G / "why_masks/rows.parquet")["uid"].astype(str)); sp = {a for a, u in zip(pid, C["uids"]) if str(u) in seen}; assert len(seen) == 1219 and sum(str(u) in seen for u in C["uids"]) == 1219; keep = np.flatnonzero([a not in sp for a in pid]); pos = {int(k): i for i, k in enumerate(keep)}
pid = np.asarray(pid)[keep]; up = np.unique(pid); wh = {a: keep[np.flatnonzero(pid == a)] for a in up}
def met(m, idx, p): o = S.metrics(C, m, idx, p); o["branch_r"] = float(np.nanmean([o[f"seg_r_{g}"] for g in BR])); o["branch_auroc"] = float(np.nanmean([o[f"seg_auroc_{g}"] for g in BR])); return o
n = len(keep); pl0 = pl[pl.row.isin(keep)]; pt = {m: met(m, keep, pl0.assign(row=[pos[int(x)] for x in pl0.row])) for m in M}
def w(b):
    g = np.random.default_rng(b); idx = np.concatenate([wh[a] for a in g.choice(up, len(up))]); pr = [(k, p) for p, s in enumerate(idx) for k in rows.get(int(s), ())]
    return [met(m, idx, pl.iloc[[k for k, _ in pr]].assign(row=[p for _, p in pr])) for m in M]
with mp.get_context("fork").Pool(6) as p: B = p.map(w, range(nb), chunksize=5)
ci = lambda x: [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]; fx = lambda o, r: sum(WT[k] * (o[k] - r[k]) / SD[k] for k in SD) / 7; out = dict(n=n, draws=nb, points={m: {k: v for k, v in pt[m].items() if isinstance(v, float)} for m in M})
for a, b in (("M", "A"), ("M", "N"), ("M", "v19"), ("N", "A")):
    i, j = M.index(a), M.index(b); K = [k for k, v in pt[a].items() if isinstance(v, float) and isinstance(pt[b].get(k), float) and np.isfinite(v)]; e = {}
    for k in K: d = np.array([x[i][k] - x[j][k] for x in B]); e[k] = dict(diff=pt[a][k] - pt[b][k], ci95=ci(d), sd=float(np.nanstd(d, ddof=1)))
    out[f"{a}-{b}"] = dict(metrics=e)

K = ["T1_macro_auroc17", "T2_r17_imaged", "T2_r_distal3_imaged", "branch_auroc", "branch_r", "T3T4_pressure_pooled_auroc", "calcif_auprc_micro"]
res = dict(n=n, draws=nb, points={m: {k: pt[m][k] for k in K} for m in M}, **{c: {k: out[c]["metrics"][k] for k in K if k in out[c]["metrics"]} for c in ("M-A", "M-N", "M-v19")}); (H / "result_mixed_unseen.json").write_text(json.dumps(res, indent=1))
print("n", n, "patients", len(up))
for k in K: print(k, {m: round(pt[m][k], 3) for m in M}, {c: (round(res[c][k]["diff"], 4), [round(x, 4) for x in res[c][k]["ci95"]]) for c in ("M-A", "M-N", "M-v19") if k in res[c]})
