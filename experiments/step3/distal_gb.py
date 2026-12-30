"""Distal severity: gradient boosting on top of the linear token heads.

Stage A: the fit_heads_v2 ridge (PCA256 tokens + geometry) for the target segment and its upstream
segments, out-of-fold on training studies. Stage B: HistGradientBoosting on the stage-A predictions plus
per-class mask mass (an absent distal mask with a present upstream mask suggests occlusion) and geometry.
Reports Pearson r on test and on the stenosis-present subset."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from fit_heads import SEG2CLS, labels, load_features, study_table
from fit_heads_v2 import GEO, design, fit, load_tokens

UPSTREAM = {"dist_lad": ["prox_lad", "mid_lad", "dist_lad", "D1", "D2"], "dist_lcx": ["prox_lcx", "mid_lcx", "dist_lcx", "om1", "om2"],
            "dist_rca": ["prox_rca", "mid_rca", "dist_rca", "pda", "posterolateral"]}


def stage_a(tr, gtr, te, gte, Ltr, Lte, s):
    Xtr, Xte = design(tr, gtr, Ltr.index, s), design(te, gte, Lte.index, s)
    y = Ltr[f"{s}_stenosis"].fillna(0).values; g = Ltr.patient_id_anon.values
    m, alpha, _ = fit(Xtr, y, g, "reg"); oof = np.zeros(len(y))
    for a, b in GroupKFold(5).split(Xtr, y, g):
        oof[b] = clone(m).fit(Xtr[a], y[a]).predict(Xtr[b])
    return oof, m.predict(Xte)


def side(per, geo, uids, s):
    M = np.log1p(np.array([per[u][1] for u in uids]))
    cls = SEG2CLS[s][0]
    g = np.array([[geo.get(f"{cls}_{k}", pd.Series(dtype=float)).get(u, np.nan) for k in GEO] for u in uids], float)
    return np.hstack([M, g])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tok", nargs="+", required=True); ap.add_argument("--train-geo", nargs="+", required=True)
    ap.add_argument("--test-tok", nargs="+", required=True); ap.add_argument("--test-geo", nargs="+", required=True)
    ap.add_argument("--train-videos", nargs="+", required=True); ap.add_argument("--test-videos", required=True)
    ap.add_argument("--train-splits", default="val"); ap.add_argument("--out", default="distal_gb")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)
    trv = pd.concat([pd.read_parquet(f) for f in a.train_videos]); tev = pd.read_parquet(a.test_videos)
    tr, te = load_tokens(a.train_tok, trv), load_tokens(a.test_tok, tev)
    gtr, pcas = study_table(load_features(a.train_geo).reset_index(drop=True)); gte, _ = study_table(load_features(a.test_geo).reset_index(drop=True), pcas)
    Ltr = labels(list(tr)); Ltr = Ltr[Ltr.Split.isin(a.train_splits.split(","))]; Lte = labels(list(te))
    cache = {}; res = []; pred = pd.DataFrame(index=Lte.index)
    for s, ups in UPSTREAM.items():
        A_tr, A_te = [], []
        for u in ups:
            if u not in cache: cache[u] = stage_a(tr, gtr, te, gte, Ltr, Lte, u); print("stage A", u, flush=True)
            A_tr.append(cache[u][0]); A_te.append(cache[u][1])
        Xtr = np.hstack([np.array(A_tr).T, side(tr, gtr, Ltr.index, s)]); Xte = np.hstack([np.array(A_te).T, side(te, gte, Lte.index, s)])
        y = Ltr[f"{s}_stenosis"].fillna(0).values; yt = Lte[f"{s}_stenosis"].fillna(0).values; g = Ltr.patient_id_anon.values
        best, bs = None, -1
        for lr, leaf in [(0.03, 20), (0.03, 50), (0.1, 50)]:
            oof = np.zeros(len(y))
            for i, j in GroupKFold(5).split(Xtr, y, g):
                oof[j] = HistGradientBoostingRegressor(learning_rate=lr, min_samples_leaf=leaf, max_iter=300, l2_regularization=1.0, random_state=0).fit(Xtr[i], y[i]).predict(Xtr[j])
            r = pearsonr(y, oof)[0]
            if r > bs: best, bs = (lr, leaf), r
        m = HistGradientBoostingRegressor(learning_rate=best[0], min_samples_leaf=best[1], max_iter=300, l2_regularization=1.0, random_state=0).fit(Xtr, y)
        p = m.predict(Xte); pred[f"{s}_sev"] = p; lin = np.array(A_te[ups.index(s)])
        pos = yt > 0
        row = dict(segment=s, r_gb=pearsonr(yt, p)[0], r_linear=pearsonr(yt, lin)[0], cv_r_gb=bs, cv_r_linear=pearsonr(y, np.array(A_tr[ups.index(s)]))[0],
                   r_gb_present=pearsonr(yt[pos], p[pos])[0], r_linear_present=pearsonr(yt[pos], lin[pos])[0], n_present=int(pos.sum()), params=str(best))
        res.append(row); print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    pd.DataFrame(res).to_csv(out / "test_metrics.csv", index=False); pred.join(Lte[[f"{s}_stenosis" for s in UPSTREAM]]).to_parquet(out / "test_predictions.parquet")


if __name__ == "__main__":
    main()
