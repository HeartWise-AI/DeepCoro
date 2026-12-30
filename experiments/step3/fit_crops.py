"""Distal heads with crop tokens (crops.py) added to the v2 design (fit_heads_v2).

Study level: crop features are mass-weighted means over videos of the group-pooled tokens, plus the mean crop
token, log total mass and number of videos with a crop. Compared on the same studies against the v2 design
alone and crop features alone."""
import argparse, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
from fit_heads import labels, load_features, study_table, thr
from fit_heads_v2 import design, fit, load_tokens

TARGETS = {"dist_lad": "dist_lad", "dist_lcx": "dist_lcx", "mid_lad": "lad", "prox_lad": "lad"}


def crop_table(dirs, videos, group):
    stem2uid = dict(zip(videos.FileName.map(lambda p: Path(p).name.replace(".dcm.avi", "")), videos.StudyInstanceUID)); acc = {}
    for d in dirs:
        for f in glob.glob(f"{d}/crop/*.npz"):
            u = stem2uid.get(Path(f).stem)
            if u is None: continue
            z = np.load(f)
            if f"{group}_mass" not in z.files: continue
            m = float(z[f"{group}_mass"]); a = acc.setdefault(u, [np.zeros(1024), np.zeros(1024), 0.0, 0])
            a[0] += z[f"{group}_pooled"].astype(np.float64) * m; a[1] += z[f"{group}_glob"]; a[2] += m; a[3] += 1
    return {u: np.concatenate([p / max(m, 1e-6), g / n, [np.log1p(m), n]]) for u, (p, g, m, n) in acc.items()}


def crop_design(tab, uids):
    return np.array([tab.get(u, np.zeros(2050)) for u in uids])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tok", nargs="+", required=True); ap.add_argument("--train-geo", nargs="+", required=True)
    ap.add_argument("--train-crop", nargs="+", required=True); ap.add_argument("--train-videos", nargs="+", required=True)
    ap.add_argument("--test-tok", nargs="+", required=True); ap.add_argument("--test-geo", nargs="+", required=True)
    ap.add_argument("--test-crop", nargs="+", required=True); ap.add_argument("--test-videos", required=True)
    ap.add_argument("--train-splits", default="val"); ap.add_argument("--out", default="crops_heads")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)
    trv = pd.concat([pd.read_parquet(f) for f in a.train_videos]); tev = pd.read_parquet(a.test_videos)
    tr, te = load_tokens(a.train_tok, trv), load_tokens(a.test_tok, tev)
    gtr, pcas = study_table(load_features(a.train_geo).reset_index(drop=True)); gte, _ = study_table(load_features(a.test_geo).reset_index(drop=True), pcas)
    Ltr = labels(list(tr)); Ltr = Ltr[Ltr.Split.isin(a.train_splits.split(","))]; Lte = labels(list(te))
    res = []; pred = pd.DataFrame(index=Lte.index)
    for s, grp in TARGETS.items():
        ctr, cte = crop_table(a.train_crop, trv, grp), crop_table(a.test_crop, tev, grp)
        print(s, "studies with crops: train", sum(u in ctr for u in Ltr.index), "test", sum(u in cte for u in Lte.index), flush=True)
        base_tr, base_te = design(tr, gtr, Ltr.index, s), design(te, gte, Lte.index, s)
        c_tr, c_te = crop_design(ctr, Ltr.index), crop_design(cte, Lte.index)
        y = Ltr[f"{s}_stenosis"].fillna(0).values; yt = Lte[f"{s}_stenosis"].fillna(0).values; g = Ltr.patient_id_anon.values
        b, bt = (y >= thr(s)).astype(int), (yt >= thr(s)).astype(int); row = dict(segment=s)
        for name, Xtr, Xte in [("base", base_tr, base_te), ("crop", c_tr, c_te), ("base+crop", np.hstack([base_tr, c_tr]), np.hstack([base_te, c_te]))]:
            mr, _, cvr = fit(Xtr, y, g, "reg"); p = mr.predict(Xte)
            mc, _, cva = fit(Xtr, b, g, "clf"); pb = mc.predict_proba(Xte)[:, 1]
            row.update({f"r_{name}": pearsonr(yt, p)[0], f"auroc_{name}": roc_auc_score(bt, pb), f"cv_r_{name}": cvr})
            pred[f"{s}_sev_{name}"] = p; pred[f"{s}_bin_{name}"] = pb
        res.append(row); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    pd.DataFrame(res).to_csv(out / "test_metrics.csv", index=False); pred.to_parquet(out / "test_predictions.parquet")


if __name__ == "__main__":
    main()
