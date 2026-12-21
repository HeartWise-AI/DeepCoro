"""Descriptive 2025 held-out row (prereg_v21.md deviation 2026-12-15 00:23 ET: 766 studies / 708 patients of 2025 that the
canonical policy kept out of validation; scored once per locked model). Same metric code as score_v21.py (score_v21.metrics, same
patient bootstrap, seed 0); only the label sources differ, because the 2017-2024 label files do not contain 2025:
  stenosis   curated_v21/val_2025_heldout_studies.parquet {g}_stenosis (% ; binary >= 70, left main >= 50)
  lesions    same table, {g}_{calcif,thrombus,cto}_lesion_target
  pressure   curated_v21/pressure_labels_2025.parquet, prox/mid LAD rows of these studies (FFR <= .80, iFR <= .89)
  CABG       curated_v21/studies_2025.parquet cabg (excluded from total occlusion, as in score_v21)
  imaged     imaged_mask.build on the 2025 bags returns all True (2025 videos are not in its 2017-2024 metadata), so the
             'imaged' stenosis metrics equal the 'all' ones for this row.
Descriptive only: no selection or release role. Usage: score_heldout2025.py OUT.json [--boot N] NAME=PREDICTIONS.parquet ..."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent)); import score_v21 as SV  # noqa: E402
H = Path("/volume/DeepCoro/experiments/cohorts/curated_v21")


def build(models):
    t = pd.read_parquet(H / "val_2025_heldout_studies.parquet"); t = t.loc[t.files.map(len) > 0]
    t = t.assign(uid=t.uid.astype(str)).set_index("uid")
    P, paths = {}, {}
    for n, f in models.items():
        SV.REGISTRY[n] = {"heldout": (Path(f), None)}; P[n], paths[n] = SV.load_model(n, "heldout")
    uids = sorted(set(t.index).intersection(*[set(p.index) for p in P.values()]))
    assert len(uids) == len(t), f"predictions cover {len(uids)} of {len(t)} held-out studies"
    t = t.reindex(uids)
    Y = np.stack([t[f"{g}_stenosis"].to_numpy(float) for g in SV.SEGS], 1)
    img = SV.imaged_mask.build(bags=str(H / "val_2025_heldout_bags.json")).reindex(uids)[SV.S17].fillna(True).astype(bool).to_numpy()
    st = pd.read_parquet(H / "studies_2025.parquet"); key = "uid" if "uid" in st else "StudyInstanceUID"
    cabg = st.assign(k=st[key].astype(str)).drop_duplicates("k").set_index("k").cabg.reindex(uids).fillna(False).astype(bool).to_numpy()
    LY = {l: np.stack([t[f"{g}_{l}_lesion_target"].to_numpy(float) for g in SV.SL.SEGS], 1) for l in SV.LESIONS}
    pl = pd.read_parquet(H / "pressure_labels_2025.parquet")
    pl = pl[pl.StudyInstanceUID.astype(str).isin(uids) & pl.position.isin(["prox_lad", "mid_lad"])].copy()
    pos = {u: i for i, u in enumerate(uids)}; pl["row"] = pl.StudyInstanceUID.astype(str).map(pos)
    return dict(uids=uids, Y=Y, pid=t.patient_id_anon.astype(str).to_numpy(), img=img, cabg=cabg, LY=LY, pl=pl,
                P={n: P[n].reindex(uids) for n in models}, paths={n: str(p) for n, p in paths.items()})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--boot", type=int, default=2000); ap.add_argument("models", nargs="+")
    a = ap.parse_args(); models = dict(m.split("=", 1) for m in a.models); names = list(models)
    t0 = time.time(); C = build(models); n = len(C["uids"])
    rows_of = {}
    for i, r in enumerate(C["pl"].row.to_numpy()): rows_of.setdefault(r, []).append(i)
    pt = {m: SV.metrics(C, m, np.arange(n), C["pl"]) for m in names}
    pid = C["pid"]; up = np.unique(pid); where = {q: np.flatnonzero(pid == q) for q in up}; rng = np.random.default_rng(0)
    plr = C["pl"].reset_index(drop=True); bs = {m: [] for m in names}
    for b in range(a.boot):  # identical to score_v21.main
        idx = np.concatenate([where[q] for q in rng.choice(up, len(up))])
        pr = [(k, p_) for p_, s in enumerate(idx) for k in rows_of.get(s, ())]
        prow = plr.iloc[[k for k, _ in pr]].assign(row=[p_ for _, p_ in pr]) if pr else plr.iloc[:0]
        for m in names:
            bs[m].append({k: v for k, v in SV.metrics(C, m, idx, prow).items() if isinstance(v, float)})
        if b % 200 == 0: print(f"boot {b}/{a.boot} {time.time()-t0:.0f}s", flush=True)
    ref = names[0]; ci = lambda x: [round(float(np.nanpercentile(x, 2.5)), 4), round(float(np.nanpercentile(x, 97.5)), 4)]
    out = {"split": "heldout2025", "note": __doc__, "n_studies": n, "n_patients": int(len(up)), "n_bootstrap": a.boot, "seed": 0,
           "n_pressure": {"FFR": int((C["pl"].kind == "FFR").sum()), "iFR": int((C["pl"].kind == "iFR").sum()), "abnormal": int(C["pl"].abnormal.sum())},
           "n_cabg_excluded_from_T6": int(C["cabg"].sum()), "predictions": C["paths"], "reference_for_deltas": ref, "models": {}}
    for m in names:
        d = pd.DataFrame(bs[m]); r = pd.DataFrame(bs[ref]); res = {}
        for k, v in pt[m].items():
            if not isinstance(v, float): res[k] = v; continue
            e = {"point": round(v, 4), "ci": ci(d[k])}
            if m != ref and k in r:
                e["minus_" + ref] = [round(v - pt[ref][k], 4), *ci(d[k] - r[k])]
            res[k] = e
        out["models"][m] = res
    Path(a.out).write_text(json.dumps(out, indent=1)); print(f"SCORE_HELDOUT_DONE {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
