"""Scores arm N of prereg_direct_masks.md with score_v21.py's own code (validation only), then the pre-set branch read-out."""
import sys, json, re, os, numpy as np, pandas as pd
from pathlib import Path
H = Path(__file__).parent; J = Path("/volume/wt/DeepCoro-jepa-v21/experiments/jepa_v21_seg"); sys.path.insert(0, str(J))
import score_v21 as S
d = pd.concat([pd.read_parquet(H / f"n_val_{i}of3.parquet") for i in range(3)]).drop_duplicates("StudyInstanceUID"); assert len(d) == 4647, len(d)
d.to_parquet(H / "n_val_all.parquet"); f = H / "n_val_scorer.parquet"; d[[c for c in d if not c.endswith("_ncrops")]].to_parquet(f)
for p in ("n_val_all.parquet", "n_val_scorer.parquet"): os.chmod(H / p, 0o600)
S.REGISTRY["N_direct"] = {"val": (f, None)}; NM = ["v19", "s2_v19+v4masks", "N_direct"]
sys.argv = ["score", "--split", "val", "--out", str(H / "score_all.json"), *NM]; S.main() if not (H / 'score_all.json').exists() else None
C = S.build("val", NM); BR = ["D1", "D2", "om1", "om2", "bx", "pda", "posterolateral"]; pid = C["pid"]; Y = C["Y"]; IMG = C["img"]
sev = {n: C["P"][n][[f"{g}_sev" for g in S.S17]].to_numpy(float) for n in NM}
def seg(n, ix, extra=None):
    o = []
    for g in BR:
        j = S.S17.index(g); m = np.isfinite(Y[ix, j]) & np.isfinite(sev[n][ix, j]) & IMG[ix, j]
        if extra is not None: m &= extra[ix, j]
        o.append(S.pearson(sev[n][ix, j][m], Y[ix, j][m]))
    return np.array(o)
nc = lambda p: pd.read_parquet(p).assign(k=lambda x: x.StudyInstanceUID.astype(str)).set_index("k").reindex(C["uids"])[[f"{g}_ncrops" for g in S.S17]].to_numpy() > 0
cn, cs = nc(H / "n_val_all.parquet"), nc(J / "diag/s2_new_val_predictions.parquet"); full = np.arange(len(pid)); up = np.unique(pid); w = {q: np.flatnonzero(pid == q) for q in up}; rng = np.random.default_rng(0); B = {n: [] for n in NM}
for b in range(2000):
    ix = np.concatenate([w[q] for q in rng.choice(up, len(up))])
    for n in NM: B[n].append(np.nanmean(seg(n, ix)))
ci = lambda a, b: [round(float(np.nanmean(seg(a, full)) - np.nanmean(seg(b, full))), 4), *[round(float(x), 4) for x in np.percentile(np.array(B[a]) - np.array(B[b]), [2.5, 97.5])]]
only = cn & ~cs  # own crop with the network, none with the v4 decoder (v19.2's own crop log was not saved per study)
out = dict(branch_r={n: round(float(np.nanmean(seg(n, full))), 4) for n in NM}, N_minus_v19=ci(NM[2], NM[0]), N_minus_S2=ci(NM[2], NM[1]), S2_minus_v19=ci(NM[1], NM[0]),
    crop_share={"network": dict(zip(S.S17, cn.mean(0).round(3).tolist())), "v4_decoder": dict(zip(S.S17, cs.mean(0).round(3).tolist()))},
    newly_cropped={g: dict(n=int((only & IMG & np.isfinite(Y[:, :17]))[:, S.S17.index(g)].sum()), r_v19=round(float(seg(NM[0], full, only)[k]), 3), r_N=round(float(seg(NM[2], full, only)[k]), 3)) for k, g in enumerate(BR)})
a = json.load(open(H / "score_all.json"))["models"]["N_direct"]; r17 = a["T2_r17_imaged"]["minus_v19"]; au = a["T1_macro_auroc17"]["minus_v19"]
out["rule"] = dict(branch=out["N_minus_v19"], r17=r17, auroc17=au, met=bool(out["N_minus_v19"][0] >= .010 and out["N_minus_v19"][1] > 0 and r17[0] >= -.005 and au[0] >= -.005))
json.dump(out, open(H / "result.json", "w"), indent=1); print("RESULT", json.dumps(out))
