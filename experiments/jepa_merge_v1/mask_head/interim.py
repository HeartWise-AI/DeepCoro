"""Hourly interim table (Robert, 2026-12-28): merged A with new masks (N), old masks (A) and v19.2 on the validation studies finished so far.
Progress only: the rule of prereg_mask_reading.md is applied once, on all 4,647. Validation parts only, no test file is opened."""
import glob, json, multiprocessing as mp, sys, time
from pathlib import Path
sys.dont_write_bytecode = True; H = Path(__file__).resolve().parent; sys.path.insert(0, str(H.parents[1] / "jepa_v21_seg"))
import numpy as np, pandas as pd, score_v21 as S
G = S.ST / "merge_v1"; X = Path(sys.argv[1]); nb = int(sys.argv[2]) if len(sys.argv) > 2 else 500
q = pd.concat([pd.read_parquet(f) for p in ("early", "rest") for f in sorted(glob.glob(str(G / f"N_{p}/parts/*_predictions.parquet")))]); q = q.reset_index().set_index("StudyInstanceUID") if q.index.name != "StudyInstanceUID" else q; assert not q.index.duplicated().any(); q.to_parquet(X / "N_partial.parquet")
S.REGISTRY["A"] = {"val": (G / "A_full_predictions.parquet", None)}; S.REGISTRY["N"] = {"val": (X / "N_partial.parquet", None)}; M = ["v19", "A", "N"]; (X / "done_bags.json").write_text(json.dumps({"studies": [{"StudyInstanceUID": str(u)} for u in q.index]})); C = S.build("val", M, common_bags=str(X / "done_bags.json")); n = len(C["uids"])
BR = ["D1", "D2", "om1", "om2", "bx", "pda", "posterolateral"]; DI = ["dist_lad", "dist_lcx", "dist_rca"]; pl = C["pl"].reset_index(drop=True); pid = C["pid"]; up = np.unique(pid); wh = {a: np.flatnonzero(pid == a) for a in up}; rows = {}
for i, x in enumerate(pl.row.to_numpy()): rows.setdefault(int(x), []).append(i)
def met(m, idx, p):
    o = S.metrics(C, m, idx, p)
    for k, gs in (("branch", BR), ("distal", DI)):
        for t in ("r", "auroc"): o[f"{k}_{t}"] = float(np.nanmean([o.get(f"seg_{t}_{g}", np.nan) for g in gs]))
    o["T1_macro_auroc17"] = float(np.nanmean([o[f"seg_auroc_{g}"] for g in S.S17]))  # segments with both classes among the finished studies
    return {k: v for k, v in o.items() if isinstance(v, float)}
pt = {m: met(m, np.arange(n), pl) for m in M}
def w(b):
    g = np.random.default_rng(b); idx = np.concatenate([wh[a] for a in g.choice(up, len(up))]); pr = [(k, p) for p, s in enumerate(idx) for k in rows.get(int(s), ())]
    return [met(m, idx, pl.iloc[[k for k, _ in pr]].assign(row=[p for _, p in pr])) for m in M]
if __name__ == "__main__":
    with mp.get_context("fork").Pool(6) as p: B = p.map(w, range(nb), chunksize=5)
    out = dict(n=n, of=4647, patients=len(up), pressure_rows=len(pl), at=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), rows={})
    for k in pt["N"]:
        if not all(k in pt[m] and np.isfinite(pt[m][k]) for m in M): continue
        d = [b[2].get(k, np.nan) - b[1].get(k, np.nan) for b in B]; out["rows"][k] = dict(v19=pt["v19"][k], A_old=pt["A"][k], A_new=pt["N"][k], new_minus_old=pt["N"][k] - pt["A"][k], ci95=[float(v) for v in np.nanpercentile(d, [2.5, 97.5])])
    (X / "interim.json").write_text(json.dumps(out, indent=1)); print("n", n, "pressure rows", len(pl))
    for k, r in out["rows"].items():
        if k.startswith(("T", "cto", "calcif", "thromb", "branch", "distal", "seg_auroc", "seg_r")): print(f"{k:32s} {r['v19']:.3f} {r['A_old']:.3f} {r['A_new']:.3f} {r['new_minus_old']:+.3f} [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]")
