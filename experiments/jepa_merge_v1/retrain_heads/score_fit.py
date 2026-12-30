"""One validation read of the refitted output parts (R) against new masks without refit (N), old masks (A) and v19.2; rule in plan_retrain_heads.md.
Usage: score_fit.py DRAWS | score_fit.py tool DRAWS   (tool: A and B stand in for N and R, result not saved)"""
import json, multiprocessing as mp, sys
from pathlib import Path
sys.dont_write_bytecode = True; H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parents[1] / "jepa_v21_seg"))
import numpy as np, pandas as pd, score_v21 as S
G = S.ST / "merge_v1"; O = G / "retrain_heads"; tool = sys.argv[1] == "tool"; nb = int(sys.argv[-1]); nf, rf = (G / "A_full_predictions.parquet", G / "B_full_predictions.parquet") if tool else (G / "N_full_predictions.parquet", O / "R_full_predictions.parquet")
if not tool:
    assert not (H / "result_fit.json").exists(), "validation already read"; q = pd.read_parquet(nf); q.index = q.index.astype(str); r = pd.read_parquet(O / "val_new_columns.parquet"); assert len(q) == 4647 and set(q.index) == set(r.index) and set(r) <= set(q), sorted(set(r) - set(q))
    q[list(r)] = r.reindex(q.index); assert np.isfinite(q[list(r)].to_numpy(float)).all(); q.to_parquet(rf)
S.REGISTRY.update(A={"val": (G / "A_full_predictions.parquet", None)}, N={"val": (nf, None)}, R={"val": (rf, None)}); M = ["v19", "A", "N", "R"]; C = S.build("val", M); n = len(C["uids"]); assert n == 4647
SD = dict(T2_r17_imaged=.00395, T3_ffr_auroc=.0525, T3_ffr_r=.0736, T4_ifr_auroc=.0231, T4_ifr_r=.0447, cto_auprc_macro=.0132, cto_auprc_micro=.0126, calcif_auprc_macro=.00945, calcif_auprc_micro=.00716); WT = {k: .5 if "auprc" in k else 1. for k in SD}
pl = C["pl"].reset_index(drop=True); pid = C["pid"]; up = np.unique(pid); wh = {a: np.flatnonzero(pid == a) for a in up}; rows = {}
for i, x in enumerate(pl.row.to_numpy()): rows.setdefault(int(x), []).append(i)
pt = {m: S.metrics(C, m, np.arange(n), pl) for m in M}
def w(b):
    g = np.random.default_rng(b); idx = np.concatenate([wh[a] for a in g.choice(up, len(up))]); pr = [(k, p) for p, s in enumerate(idx) for k in rows.get(int(s), ())]
    return [S.metrics(C, m, idx, pl.iloc[[k for k, _ in pr]].assign(row=[p for _, p in pr])) for m in M]
with mp.get_context("fork").Pool(6) as p: B = p.map(w, range(nb), chunksize=5)
ci = lambda x: [float(v) for v in np.nanpercentile(x, [2.5, 97.5])]; fx = lambda o, r: sum(WT[k] * (o[k] - r[k]) / SD[k] for k in SD) / 7; out = dict(n=n, draws=nb, points={m: {k: v for k, v in pt[m].items() if isinstance(v, float)} for m in M})
for a, b in (("R", "N"), ("R", "A"), ("R", "v19"), ("N", "A")):
    i, j = M.index(a), M.index(b); out[f"{a}-{b}"] = dict(common_scale=dict(point=fx(pt[a], pt[b]), ci95=ci([fx(x[i], x[j]) for x in B])), metrics={k: dict(diff=v - pt[b][k], ci95=ci(np.array([x[i][k] - x[j][k] for x in B]))) for k, v in pt[a].items() if isinstance(v, float) and isinstance(pt[b].get(k), float) and np.isfinite(v)})
D = lambda p, k: out[p]["metrics"][k]; same = {k: D("R-N", k)["diff"] for k in ("T2_r17_imaged", "T1_macro_auroc17", "calcif_auprc_micro", "thrombus_auprc_micro")}; assert tool or max(map(abs, same.values())) < 1e-9, same
c = dict(cto_better_than_no_refit=D("R-N", "cto_auprc_micro")["ci95"][0] > 0, cto_not_below_old_masks=D("R-A", "cto_auprc_micro")["diff"] >= 0, pressure_auroc=D("R-A", "T3T4_pressure_pooled_auroc")["diff"] > -.03, ifr_r=D("R-A", "T4_ifr_r")["diff"] > -.03, common_vs_old_masks=out["R-A"]["common_scale"]["point"] >= 0, common_vs_v19=out["R-v19"]["common_scale"]["ci95"][0] > 0)
out["checks"] = {k: bool(v) for k, v in c.items()}; out["adopted"] = bool(all(c.values()))
if not tool: (H / "result_fit.json").write_text(json.dumps(out, indent=1))
print("FIT_SCORED", "tool" if tool else out["adopted"], out["checks"], {k: round(out[k]["common_scale"]["point"], 3) for k in ("R-N", "R-A", "R-v19", "N-A")})
