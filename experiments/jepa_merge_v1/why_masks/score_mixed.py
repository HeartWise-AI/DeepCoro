"""Validation: merged model A with mixed masks (M: new for the crops, old for the full views) against old masks (A), new masks (N) and v19.2 (prereg_mixed_masks.md)."""
import json, multiprocessing as mp, sys
from pathlib import Path
sys.dont_write_bytecode = True; H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parents[1] / "jepa_v21_seg"))
import numpy as np, pandas as pd, score_v21 as S
G = S.ST / "merge_v1"; nb = int(sys.argv[1]); f = G / "N_full_predictions.parquet"; fm = G / "why_masks/mixed_full_predictions.parquet"; q = pd.concat([pd.read_parquet(p) for p in sorted((G / "why_masks/mixed_parts").glob("*.parquet"))]); assert len(q) == 4647 and not q.index.duplicated().any(); q.to_parquet(fm)
S.REGISTRY["A"] = {"val": (G / "A_full_predictions.parquet", None)}; S.REGISTRY["N"] = {"val": (f, None)}; S.REGISTRY["M"] = {"val": (fm, None)}; M = ["v19", "A", "N", "M"]; C = S.build("val", M); n = len(C["uids"]); assert n == 4647
SD = dict(T2_r17_imaged=.00395, T3_ffr_auroc=.0525, T3_ffr_r=.0736, T4_ifr_auroc=.0231, T4_ifr_r=.0447, cto_auprc_macro=.0132, cto_auprc_micro=.0126, calcif_auprc_macro=.00945, calcif_auprc_micro=.00716); WT = {k: .5 if "auprc" in k else 1. for k in SD}; BR = ["D1", "D2", "om1", "om2", "bx", "pda", "posterolateral"]
pl = C["pl"].reset_index(drop=True); pid = C["pid"]; up = np.unique(pid); wh = {a: np.flatnonzero(pid == a) for a in up}; rows = {}
for i, x in enumerate(pl.row.to_numpy()): rows.setdefault(int(x), []).append(i)
def met(m, idx, p): o = S.metrics(C, m, idx, p); o["branch_r"] = float(np.nanmean([o[f"seg_r_{g}"] for g in BR])); o["branch_auroc"] = float(np.nanmean([o[f"seg_auroc_{g}"] for g in BR])); return o
pt = {m: met(m, np.arange(n), pl) for m in M}
def w(b):
    g = np.random.default_rng(b); idx = np.concatenate([wh[a] for a in g.choice(up, len(up))]); pr = [(k, p) for p, s in enumerate(idx) for k in rows.get(int(s), ())]
    return [met(m, idx, pl.iloc[[k for k, _ in pr]].assign(row=[p for _, p in pr])) for m in M]
with mp.get_context("fork").Pool(6) as p: B = p.map(w, range(nb), chunksize=5)
ci = lambda x: [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]; fx = lambda o, r: sum(WT[k] * (o[k] - r[k]) / SD[k] for k in SD) / 7; out = dict(n=n, draws=nb, points={m: {k: v for k, v in pt[m].items() if isinstance(v, float)} for m in M})
for a, b in (("M", "A"), ("M", "N"), ("M", "v19"), ("N", "A")):
    i, j = M.index(a), M.index(b); K = [k for k, v in pt[a].items() if isinstance(v, float) and isinstance(pt[b].get(k), float) and np.isfinite(v)]; e = {}
    for k in K: d = np.array([x[i][k] - x[j][k] for x in B]); e[k] = dict(diff=pt[a][k] - pt[b][k], ci95=ci(d), sd=float(np.nanstd(d, ddof=1)))
    out[f"{a}-{b}"] = dict(common_scale=dict(point=fx(pt[a], pt[b]), ci95=ci([fx(x[i], x[j]) for x in B])), agreed=float(sum(WT[k] * e[k]["diff"] / e[k]["sd"] for k in SD) / 7), metrics=e)
d, n, v = out["M-A"], out["M-N"], out["M-v19"]; L = lambda k: d["metrics"][k]["ci95"][0]; F = lambda k: d["metrics"][k]["diff"]
c = dict(r=L("T2_r17_imaged") > -.005, auroc=L("T1_macro_auroc17") > -.005, cto_vs_old=F("cto_auprc_micro") >= 0, cto_vs_new=n["metrics"]["cto_auprc_micro"]["ci95"][0] > 0, pressure=F("T3T4_pressure_pooled_auroc") > -.03, ifr_r=F("T4_ifr_r") > -.03, common=d["common_scale"]["point"] >= 0, common_vs_v19=v["common_scale"]["ci95"][0] > 0)
out["checks"] = {k: bool(x) for k, x in c.items()}; out["passes"] = bool(all(c.values())); (H / "result_mixed.json").write_text(json.dumps(out, indent=1)); print("MIXED_SCORED", out["passes"], out["checks"])
for k in ("T1_macro_auroc17", "T2_r17_imaged", "T3T4_pressure_pooled_auroc", "T4_ifr_r", "cto_auprc_micro", "calcif_auprc_micro", "T6_occluded_auprc", "branch_auroc", "branch_r"): print(k, {m: round(pt[m][k], 3) for m in M}, "mixed - old", round(F(k), 4), [round(x, 4) for x in d["metrics"][k]["ci95"]])
print("common scale", {k: out[k]["common_scale"] for k in ("M-A", "M-N", "M-v19", "N-A")})
