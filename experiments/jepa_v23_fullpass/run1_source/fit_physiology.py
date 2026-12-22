"""Step 5: LAD FFR/iFR abnormality from mask-guided EchoJEPA tokens + LAD geometry.

Train: LAD physiology studies in train/val splits; test: test-split physiology studies (scored once).
Both modalities are pooled with a modality indicator (FFR <=0.80, iFR <=0.89 abnormal); when a study has both,
each measurement is its own row but rows share the study's features and stay in the same CV fold."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fit_heads import load_features, study_table
from fit_heads_v2 import load_tokens

LAD_CLS = [5, 6, 7, 8, 9]
GEO = ["sten_max", "sten_area", "narrow_min", "diam_med", "diam_p10_min", "len_max", "n_views"]


def features(tok, geo, uids):
    X = []
    for u in uids:
        P, M, G = tok[u][:3]
        parts = [np.concatenate([P[c] for c in LAD_CLS]), G, np.log1p(M[LAD_CLS])]
        parts.append(np.nan_to_num(np.array([geo.get(f"{c}_{k}", pd.Series(dtype=float)).get(u, np.nan) for c in LAD_CLS for k in GEO], float), nan=-1))
        X.append(np.concatenate(parts))
    return np.array(X)


NPCA = 64


def model(C):
    steps = [StandardScaler()] + ([PCA(NPCA, random_state=0)] if NPCA else []) + [LogisticRegression(C=C, max_iter=5000, class_weight="balanced")]
    return make_pipeline(*steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tok", nargs="+", required=True); ap.add_argument("--train-geo", nargs="+", required=True)
    ap.add_argument("--test-tok", nargs="+", required=True); ap.add_argument("--test-geo", nargs="+", required=True)
    ap.add_argument("--train-videos", nargs="+", required=True); ap.add_argument("--test-videos", required=True)
    ap.add_argument("--labels", default="../step1/lad_physiology_labels.parquet"); ap.add_argument("--out", default="phys_v2")
    ap.add_argument("--pca", type=int, default=64); ap.add_argument("--cv-only", action="store_true")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)
    global NPCA; NPCA = a.pca
    lab = pd.read_parquet(a.labels); lab = lab[lab.n_diag_left_videos > 0]
    trv = pd.concat([pd.read_parquet(f) for f in a.train_videos]); tev = pd.read_parquet(a.test_videos)
    trv = trv[trv.StudyInstanceUID.isin(lab.StudyInstanceUID)]; tev = tev[tev.StudyInstanceUID.isin(lab.StudyInstanceUID)]
    ttr, tte = load_tokens(a.train_tok, trv), load_tokens(a.test_tok, tev)
    geo_tr = load_features(a.train_geo); geo_tr = geo_tr[geo_tr.StudyInstanceUID.isin(lab.StudyInstanceUID)].reset_index(drop=True)
    geo_te = load_features(a.test_geo); geo_te = geo_te[geo_te.StudyInstanceUID.isin(lab.StudyInstanceUID)].reset_index(drop=True)
    gtr, pcas = study_table(geo_tr); gte, _ = study_table(geo_te, pcas)
    tr = lab[(lab.Split != "test") & lab.StudyInstanceUID.isin(ttr)].reset_index(drop=True)
    te = lab[(lab.Split == "test") & lab.StudyInstanceUID.isin(tte)].reset_index(drop=True)
    Xtr = np.hstack([features(ttr, gtr, tr.StudyInstanceUID), (tr.kind == "FFR").values[:, None]])
    Xte = np.hstack([features(tte, gte, te.StudyInstanceUID), (te.kind == "FFR").values[:, None]])
    ytr, yte = tr.abnormal.values, te.abnormal.values
    print("train rows", len(tr), "test rows", len(te), "abnormal", ytr.mean().round(3), yte.mean().round(3), flush=True)
    best, bs = None, -1
    for C in [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]:
        oof = np.zeros(len(tr))
        for f_tr, f_va in GroupKFold(5).split(Xtr, ytr, tr.patient_id_anon):
            oof[f_va] = model(C).fit(Xtr[f_tr], ytr[f_tr]).predict_proba(Xtr[f_va])[:, 1]
        auc = roc_auc_score(ytr, oof); print(f"C={C} cv AUROC {auc:.3f}", flush=True)
        if auc > bs: best, bs, best_oof = C, auc, oof
    print("chosen C", best, "cv AUROC", round(bs, 3), flush=True)
    if a.cv_only: return
    m = model(best).fit(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]
    te["pred"] = p; tr["oof"] = best_oof
    rng = np.random.default_rng(0); res = {}
    for k in ["FFR", "iFR", "both"]:
        s = te if k == "both" else te[te.kind == k]
        boots = [roc_auc_score(s.abnormal.values[i], s.pred.values[i]) for i in (rng.integers(0, len(s), len(s)) for _ in range(1000)) if 0 < s.abnormal.values[i].sum() < len(i)]
        res[k] = dict(n=len(s), auroc=roc_auc_score(s.abnormal, s.pred), ci=np.percentile(boots, [2.5, 97.5]).round(3).tolist())
        print(k, res[k], flush=True)
    print("chosen C", best, "cv AUROC", round(bs, 3))
    te.to_parquet(out / "test_predictions.parquet"); tr.to_parquet(out / "train_oof.parquet")
    pd.DataFrame(res).T.assign(cv_auroc=bs, C=best).to_csv(out / "test_metrics.csv")


if __name__ == "__main__":
    main()
