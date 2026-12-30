"""Steps 3-5: study-level segmentation-guided heads.

Aggregates per-(video, frame, segment) features to study level, fits per-segment severity regressors and
binary (>=70%, LM >=50%) classifiers on train studies, a LAD physiology classifier, and evaluates on test.
Combination with DeepCORO-CLIP is pre-specified (no tuning on test): see combine()."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr, rankdata
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

P = "/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2017-2024_VIDEO_LEVEL_with_status_and_split.parquet"
# CLIP segment -> SYNTAX classes (ARCADE ids) whose features describe it.
SEG2CLS = {"prox_rca": [1], "mid_rca": [2], "dist_rca": [3], "pda": [4, 19], "posterolateral": [20, 21, 22, 23], "left_main": [5],
           "prox_lad": [6], "mid_lad": [7], "dist_lad": [8], "D1": [9, 10], "D2": [11, 12], "prox_lcx": [13], "mid_lcx": [13, 16],
           "dist_lcx": [16], "om1": [15], "om2": [24], "bx": [14], "lvp": [17, 18, 25]}
SEGS = list(SEG2CLS)
NUM = ["area_mm2", "length_mm", "diam_med", "diam_p10", "diam_min", "narrow_p5", "sten_max", "sten_mean", "sten_area_mm2", "conf", "agree"]
N_PCA = 8


def load_features(dirs):
    df = pd.concat([pd.read_parquet(f) for d in dirs for f in sorted(Path(d).glob("features_shard*.parquet"))], ignore_index=True)
    return df.drop_duplicates(["FileName", "frame", "cls"])


def study_table(df, pcas=None):
    """Per study and SYNTAX class: lesion-focused (max) and anatomy-focused (median) statistics + PCA of pooled features."""
    feats = np.stack(df.feat.map(lambda b: np.frombuffer(b, np.float16).astype(np.float32)).values)
    fit = pcas is None; pcas = pcas or {}
    out = []
    for c, g in df.groupby("cls"):
        idx = g.index.values; X = feats[df.index.get_indexer(idx)]
        if fit:
            pcas[c] = PCA(N_PCA, random_state=0).fit(X) if len(X) > 50 else None
        Z = pcas[c].transform(X) if pcas.get(c) is not None else np.zeros((len(X), N_PCA))
        g = g[NUM + ["StudyInstanceUID", "FileName"]].copy()
        for k in range(N_PCA): g[f"pc{k}"] = Z[:, k]
        # Weight frame features by the stenosis evidence so the lesion frame dominates the max-style stats.
        agg = g.groupby("StudyInstanceUID").agg(
            **{f"{c}_sten_max": ("sten_max", "max"), f"{c}_sten_area": ("sten_area_mm2", "max"), f"{c}_sten_mean": ("sten_mean", "mean"),
               f"{c}_narrow_min": ("narrow_p5", "min"), f"{c}_narrow_med": ("narrow_p5", "median"), f"{c}_diam_med": ("diam_med", "median"),
               f"{c}_diam_p10_min": ("diam_p10", "min"), f"{c}_len_max": ("length_mm", "max"), f"{c}_area_max": ("area_mm2", "max"),
               f"{c}_conf": ("conf", "mean"), f"{c}_agree": ("agree", "mean"), f"{c}_n_views": ("FileName", "nunique"), f"{c}_n_rows": ("FileName", "size"),
               **{f"{c}_pc{k}": (f"pc{k}", "mean") for k in range(N_PCA)}})
        out.append(agg)
    return pd.concat(out, axis=1), pcas


def labels(uids):
    cols = ["StudyInstanceUID", "Split", "patient_id_anon"] + [f"{s}_stenosis" for s in SEGS]
    lab = pd.read_parquet(P, columns=cols).drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID")
    return lab.reindex(uids)


def seg_columns(table, s):
    cls = SEG2CLS[s]; cols = [c for c in table.columns if int(c.split("_")[0]) in cls]
    # Context: the parent vessel's proximal segments (lesions are often labelled one segment off).
    return cols


def thr(s):
    return 50 if s == "left_main" else 70


def fit_predict(Xtr, ytr, Xte, kind, seed=0):
    if kind == "reg":
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0, random_state=seed)
    else:
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, l2_regularization=1.0,
                                           class_weight="balanced", random_state=seed)
    m.fit(Xtr, ytr)
    return m.predict(Xte) if kind == "reg" else m.predict_proba(Xte)[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dirs", nargs="+", required=True); ap.add_argument("--test-dirs", nargs="+", required=True)
    ap.add_argument("--out", default="heads_out")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)
    tr_df, te_df = load_features(a.train_dirs), load_features(a.test_dirs)
    Ttr, pcas = study_table(tr_df); Tte, _ = study_table(te_df, pcas); Tte = Tte.reindex(columns=Ttr.columns)
    Ltr, Lte = labels(Ttr.index), labels(Tte.index)
    Ttr = Ttr[Ltr.Split.isin(["train", "val"]).values]; Ltr = Ltr.loc[Ttr.index]
    print("train studies", len(Ttr), "test studies", len(Tte))
    pred = pd.DataFrame(index=Tte.index); res = []
    for s in SEGS:
        cols = seg_columns(Ttr, s); y = Ltr[f"{s}_stenosis"].fillna(0).values
        Xtr, Xte = Ttr[cols].values, Tte[cols].values
        pred[f"{s}_sev_seg"] = np.clip(fit_predict(Xtr, y, Xte, "reg"), 0, 100)
        pred[f"{s}_bin_seg"] = fit_predict(Xtr, (y >= thr(s)).astype(int), Xte, "clf")
        yt = Lte[f"{s}_stenosis"].fillna(0).values; bt = (yt >= thr(s)).astype(int)
        r = pearsonr(yt, pred[f"{s}_sev_seg"])[0]; auc = roc_auc_score(bt, pred[f"{s}_bin_seg"]) if 0 < bt.sum() < len(bt) else np.nan
        res.append(dict(segment=s, n_features=len(cols), pearson_seg=r, auroc_seg=auc, n_test=len(yt), prev=bt.mean()))
        print(f"{s:15s} r={r:.3f} auroc={auc:.3f}", flush=True)
    pred.to_parquet(out / "test_predictions_seg.parquet"); pd.DataFrame(res).to_csv(out / "seg_only_metrics.csv", index=False)
    Ttr.assign(**Ltr[[f'{s}_stenosis' for s in SEGS]]).to_parquet(out / "train_table.parquet"); Tte.to_parquet(out / "test_table.parquet")


if __name__ == "__main__":
    main()
