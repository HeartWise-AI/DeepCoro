"""Score merged model A against v19.2 (prereg_test_read.md). Usage: score_test.py {val|test} OUT.json N_DRAWS   (val = tool check only)"""
import json, multiprocessing as mp, sys
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jepa_v21_seg"))
import numpy as np, pandas as pd, score_v21 as S
split, outf, nb = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]); G = S.ST / "merge_v1"; O = G / "test_read"; assert not outf.exists(), "already scored"
if split == "test" and not (O / "GO_SCORE").exists(): sys.exit("HELD: old or new masks is decided on validation first (prereg_mask_reading.md); no test label read")
if split == "val": S.REGISTRY["A"] = {"val": (G / "A_full_predictions.parquet", None)}; bags, N = None, 4647
else:
    for m in ("v19", "A"): S.REGISTRY[m] = {"test": (O / f"{m}_test/predictions.parquet", None)}
    bags, N = str(O / "bags.json"), 2148
SD = dict(T2_r17_imaged=.00395, T3_ffr_auroc=.0525, T3_ffr_r=.0736, T4_ifr_auroc=.0231, T4_ifr_r=.0447, cto_auprc_macro=.0132, cto_auprc_micro=.0126, calcif_auprc_macro=.00945, calcif_auprc_micro=.00716); WT = {k: .5 if "auprc" in k else 1. for k in SD}
M = ["v19", "A"]; C = S.build(split, M, common_bags=bags); n = len(C["uids"]); assert n == N, n
for m in M: assert np.isfinite(C["P"][m][[f"{g}_{k}" for g in S.SEGS for k in ("sev", "bin", "calcif", "thrombus", "cto")]].to_numpy()).all(), m
pl = C["pl"].reset_index(drop=True); pid = C["pid"]; up = np.unique(pid); wh = {q: np.flatnonzero(pid == q) for q in up}; rows = {}
for i, x in enumerate(pl.row.to_numpy()): rows.setdefault(int(x), []).append(i)
pt = {m: S.metrics(C, m, np.arange(n), pl) for m in M}
def w(b):
    g = np.random.default_rng(b); idx = np.concatenate([wh[q] for q in g.choice(up, len(up))]); pr = [(k, p) for p, s in enumerate(idx) for k in rows.get(int(s), ())]
    return [S.metrics(C, m, idx, pl.iloc[[k for k, _ in pr]].assign(row=[p for _, p in pr])) for m in M]
with mp.get_context("fork").Pool(6) as p: B = p.map(w, range(nb), chunksize=5)
q = lambda x, a: [float(v) for v in np.nanpercentile(x, [a / 2, 100 - a / 2])]; e = {}
for k, v in pt["v19"].items():
    if not isinstance(v, float) or not isinstance(pt["A"].get(k), float) or not np.isfinite(v): continue
    a, b = np.array([x[0][k] for x in B]), np.array([x[1][k] for x in B]); d = b - a
    e[k] = dict(v19=v, v19_ci95=q(a, 5), A=pt["A"][k], A_ci95=q(b, 5), diff=pt["A"][k] - v, ci95=q(d, 5), ci9833=q(d, 100 / 60), sd=float(np.nanstd(d, ddof=1)))
fx = lambda o, r: sum(WT[k] * (o[k] - r[k]) / SD[k] for k in SD) / 7; f = [fx(x[1], x[0]) for x in B]; agreed = sum(WT[k] * e[k]["diff"] / e[k]["sd"] for k in SD) / 7
gain = {k: e[k]["diff"] > 0 and e[k]["ci9833"][0] > 0 for k in ("T2_r17_imaged", "cto_auprc_micro", "calcif_auprc_micro")}; L = lambda k: e[k]["ci95"][0]
c = dict(rule1_gain=any(gain.values()), rule2_stenosis_r=e["T2_r17_imaged"]["diff"] > 0 and L("T2_r17_imaged") > -.005, rule3_auroc=L("T1_macro_auroc17") > -.005, rule3_pressure=e["T3T4_pressure_pooled_auroc"]["diff"] > -.03,
         rule4_thrombus=all(e[k]["A_ci95"][1] >= e[k]["v19_ci95"][0] for k in ("thrombus_auprc_macro", "thrombus_auprc_micro")))
thr = np.array([50 if g == "left_main" else 70 for g in S.SEGS]); pos = {g: int((C["Y"][:, j] >= thr[j]).sum()) for j, g in enumerate(S.SEGS)}
out = dict(split=split, n_studies=n, n_patients=len(up), draws=nb, FFR=int((pl.kind == "FFR").sum()), iFR=int((pl.kind == "iFR").sum()), positives=dict(segments=pos, **{l: int(np.nansum(y)) for l, y in C["LY"].items()}), agreed_score=float(agreed), common_scale=dict(point=float(fx(pt["A"], pt["v19"])), ci95=q(f, 5)), gain={k: bool(v) for k, v in gain.items()}, checks={k: bool(v) for k, v in c.items()}, reported_only=dict(blocked_artery_lower_above_minus_03=bool(L("T6_occluded_auprc") > -.03))  # amendment 1, not part of PASS
          , PASS=bool(all(c.values())), metrics=e)
outf.write_text(json.dumps(out, indent=1)); print("SCORE_TEST_DONE", split, "PASS" if out["PASS"] else "NO PASS", out["checks"])
