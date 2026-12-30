"""Score models on the fixed 1,000-study sample: pooled, 2017-2024 half, 2025 half. Paired patient bootstrap vs v19.2 (prereg.md).
Usage: score_sample.py OUT.json BOOT NAME=TEST_PREDS[,Y2025_PREDS] ..."""
import json, multiprocessing as mp, sys
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jepa_v21_seg"))
import numpy as np, pandas as pd, score_v21 as S, score_heldout2025 as H25
O = S.ST / "test_sample_20261225"; out_f, nb = sys.argv[1], int(sys.argv[2]); mods = {k: (v.split(",") * 2)[:2] for k, v in (m.split("=", 1) for m in sys.argv[3:])}
ids = {k: [str(r["StudyInstanceUID"]) for r in json.loads((O / f"bags_{k}.json").read_text())["studies"]] for k in ("test", "y2025")}; NEW = list(mods); M = ["v19", *NEW]; tmp = {}; half = {}
base = S.ST / "v21_heldout2025/out_v19/predictions.parquet"
for m, (a, b) in mods.items():
    if m not in S.REGISTRY or "test" not in S.REGISTRY[m]:  # the test scorer has no 2025 metadata: give it the 2017-2024 half only
        t = pd.read_parquet(a); t.index = t.index.astype(str); half[m] = O / f"half_{m}.parquet"; t.loc[t.index.isin(ids["test"])].rename_axis("StudyInstanceUID").to_parquet(half[m]); S.REGISTRY[m] = {"test": (half[m], None)}
    q = pd.read_parquet(b); q.index = q.index.astype(str); full = pd.read_parquet(base).index.astype(str); assert set(ids["y2025"]) <= set(q.index)
    tmp[m] = O / f"pad_{m}.parquet"; q.reindex(full).rename_axis("StudyInstanceUID").to_parquet(tmp[m])
A = S.build("test", M, common_bags=str(O / "bags_test.json")); reg = dict(S.REGISTRY); B = H25.build({"v19": base, **tmp})
def sub(C, keep):
    i = [k for k, u in enumerate(C["uids"]) if u in set(keep)]; pos = {k: j for j, k in enumerate(i)}; pl = C["pl"][C["pl"].row.isin(i)].copy(); pl["row"] = pl.row.map(pos)
    return dict(uids=[C["uids"][k] for k in i], Y=C["Y"][i], pid=C["pid"][i], img=C["img"][i], cabg=np.asarray(C["cabg"])[i], LY={l: y[i] for l, y in C["LY"].items()}, pl=pl[["row", "kind", "value", "abnormal", "position"]].reset_index(drop=True), P={m: p.iloc[i] for m, p in C["P"].items()})
A, B = sub(A, ids["test"]), sub(B, ids["y2025"]); assert len(A["uids"]) == len(B["uids"]) == 500, (len(A["uids"]), len(B["uids"]))
for C in (A, B): assert all(np.isfinite(C["P"][m][[f"{g}_sev" for g in S.SEGS]].to_numpy()).all() for m in M)
J = {k: np.concatenate([A[k], B[k]]) for k in ("Y", "pid", "img", "cabg")}; J.update(uids=A["uids"] + B["uids"], LY={l: np.concatenate([A["LY"][l], B["LY"][l]]) for l in A["LY"]}, pl=pd.concat([A["pl"], B["pl"].assign(row=B["pl"].row + 500)], ignore_index=True), P={m: pd.concat([A["P"][m], B["P"][m]]) for m in M})
def job(z):
    C, b = CS[z[0]], z[1]; n = len(C["uids"]); idx = np.random.default_rng(b).integers(0, n, n); pr = [(k, p) for p, s in enumerate(idx) for k in C["rows"].get(int(s), ())]
    return {m: S.metrics(C, m, idx, C["pl"].iloc[[k for k, _ in pr]].assign(row=[p for _, p in pr])) for m in M}  # one study per patient
CS = dict(all=J, y2017_2024=A, y2025=B); out = {}
for C in CS.values(): C["rows"] = {int(r): list(g) for r, g in C["pl"].groupby("row").groups.items()}
ci = lambda x: [round(float(v), 4) for v in np.nanpercentile(x, [2.5, 97.5])]
for c, C in CS.items():
    n = len(C["uids"]); pt = {m: S.metrics(C, m, np.arange(n), C["pl"]) for m in M}
    with mp.get_context("fork").Pool(6) as p: R = p.map(job, [(c, b) for b in range(nb)], chunksize=10)
    o = dict(n=n, FFR=int((C["pl"].kind == "FFR").sum()), iFR=int((C["pl"].kind == "iFR").sum()), positives={l: int(np.nansum(y)) for l, y in C["LY"].items()}, models={})
    for m in M:
        o["models"][m] = {k: dict(point=round(v, 4), ci=ci([r[m][k] for r in R]), **({} if m == "v19" else {f"minus_{x}": [round(v - pt[x][k], 4), *ci([r[m][k] - r[x][k] for r in R])] for x in M[:M.index(m)]})) for k, v in pt[m].items() if isinstance(v, float) and np.isfinite(v)}
    out[c] = o
Path(out_f).write_text(json.dumps(out, indent=1)); [f.unlink() for f in (*tmp.values(), *half.values())]; print("SAMPLE_SCORED", {c: o["n"] for c, o in out.items()})
