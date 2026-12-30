"""Score merged recipes against v19.2 on validation (prereg_merge.md). 2026-12-25: agreed score uses nanstd(ddof=1), as score_v21.py does; np.std gave NaN when a draw had no positives. Usage: score_merge.py early|full A [B]"""
import json, multiprocessing as mp, sys
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jepa_v21_seg"))
import numpy as np, pandas as pd, score_v21 as S
O = Path("/volume/DeepCoro/experiments/step3/merge_v1"); mode, names = sys.argv[1], sys.argv[2:]
SD = dict(T2_r17_imaged=.00395, T3_ffr_auroc=.0525, T3_ffr_r=.0736, T4_ifr_auroc=.0231, T4_ifr_r=.0447, cto_auprc_macro=.0132, cto_auprc_micro=.0126, calcif_auprc_macro=.00945, calcif_auprc_micro=.00716)
WT = {k: .5 if "auprc" in k else 1. for k in SD}; GATE = ["T1_macro_auroc17", "T6_occluded_auroc", "T6_occluded_auprc", "thrombus_auprc_macro", "thrombus_auprc_micro"]
def pred(r):
    q = pd.concat([pd.read_parquet(O / f"{r}_{p}/val_predictions.parquet") for p in (("early",) if mode == "early" else ("early", "rest"))])
    assert not q.index.duplicated().any(); f = O / f"{r}_{mode}_predictions.parquet"; q.to_parquet(f); return f
for r in names: S.REGISTRY[r] = {"val": (pred(r), None)}
M = ["v19", *names]; C = S.build("val", M, common_bags=str(O / "bags_early.json") if mode == "early" else None); n = len(C["uids"]); assert n == (1000 if mode == "early" else 4647), n
pl = C["pl"].reset_index(drop=True); pid = C["pid"]; up = np.unique(pid); wh = {q: np.flatnonzero(pid == q) for q in up}; rows = {}
for i, x in enumerate(pl.row.to_numpy()): rows.setdefault(int(x), []).append(i)
pt = {m: S.metrics(C, m, np.arange(n), pl) for m in M}
if mode == "early":
    out = {r: pt[r]["T2_r17_imaged"] - pt["v19"]["T2_r17_imaged"] for r in names}; (O / "early.json").write_text(json.dumps(out)); print(out); sys.exit()
def w(b):
    g = np.random.default_rng(b); idx = np.concatenate([wh[q] for q in g.choice(up, len(up))]); pr = [(k, p) for p, s in enumerate(idx) for k in rows.get(int(s), ())]
    return [S.metrics(C, m, idx, pl.iloc[[k for k, _ in pr]].assign(row=[p for _, p in pr])) for m in M]
with mp.get_context("fork").Pool(6) as p: B = p.map(w, range(2000), chunksize=10)
q = lambda x, a: [float(v) for v in np.nanpercentile(x, [a / 2, 100 - a / 2])]; fx = lambda o, r: sum(WT[k] * (o[k] - r[k]) / SD[k] for k in SD) / 7; out = {}
for j, m in enumerate(M):
    if not j: out[m] = {k: v for k, v in pt[m].items() if isinstance(v, float)}; continue
    d = {k: [b[j][k] - b[0][k] for b in B] for k, v in pt[m].items() if isinstance(v, float) and isinstance(pt["v19"].get(k), float)}
    e = {k: dict(point=pt[m][k], diff=pt[m][k] - pt["v19"][k], ci95=q(d[k], 5), ci975=q(d[k], 2.5)) for k in d}; f = [fx(b[j], b[0]) for b in B]
    fixed = dict(point=fx(pt[m], pt["v19"]), ci95=q(f, 5), ci975=q(f, 2.5)); agreed = sum(WT[k] * e[k]["diff"] / np.nanstd(d[k], ddof=1) for k in SD) / 7
    gate = {k: bool(q([b[j][k] for b in B], 5)[1] >= q([b[0][k] for b in B], 5)[0]) for k in GATE}; L = lambda k: e[k]["ci975"][0]
    c = dict(r=e["T2_r17_imaged"]["diff"] >= .004 and L("T2_r17_imaged") > 0, fixed=fixed["point"] >= .4 and fixed["ci975"][0] > 0, agreed=agreed > 0, gate=all(gate.values()), occlusion=L("T6_occluded_auprc") > -.03, auroc=L("T1_macro_auroc17") > -.005, pressure=L("T3T4_pressure_pooled_auroc") > -.03)
    out[m] = dict(fixed=fixed, agreed=float(agreed), gate=gate, checks={k: bool(v) for k, v in c.items()}, PASS=bool(all(c.values())), metrics=e); print(m, "PASS" if out[m]["PASS"] else "NO", c, "fixed", fixed, "agreed", round(float(agreed), 2))
print("empty draws", {m: {k: int(np.isnan([b[j][k] for b in B]).sum()) for k in SD} for j, m in enumerate(M)}); (O / "full.json").write_text(json.dumps(out, indent=1)); print("SCORE_DONE")
