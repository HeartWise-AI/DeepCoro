"""Step 5 (stacked): LAD physiology from predicted LAD-territory stenosis + LAD geometry.

Stage A: per LAD-territory segment, ridge regressors on mask-pooled tokens are trained on stenosis-labelled
studies (--sten-tok: splits != test). Studies that are both in stage-A training and in the physiology
training set receive out-of-fold predictions. Stage B: L2 logistic regression on stage-A predictions,
LAD geometry and the modality flag, trained on train/val physiology rows, scored once on test rows."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fit_heads import labels, load_features, study_table
import fit_heads_v2 as v2

SEGS = ["left_main", "prox_lad", "mid_lad", "dist_lad", "D1", "D2"]
GEO = ["sten_max", "sten_area", "narrow_min", "diam_p10_min", "len_max"]
LAD_CLS = [5, 6, 7, 8]


def ridge(alpha=100):
    return make_pipeline(StandardScaler(), PCA(256, random_state=0), Ridge(alpha=alpha))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sten-tok", nargs="+", required=True); ap.add_argument("--sten-videos", nargs="+", required=True)
    ap.add_argument("--sten-splits", default="val")
    ap.add_argument("--phys-tok", nargs="+", required=True); ap.add_argument("--phys-geo", nargs="+", required=True); ap.add_argument("--phys-videos", nargs="+", required=True)
    ap.add_argument("--test-tok", nargs="+", required=True); ap.add_argument("--test-geo", nargs="+", required=True); ap.add_argument("--test-videos", required=True)
    ap.add_argument("--labels", default="../step1/lad_physiology_labels.parquet"); ap.add_argument("--clinical", action="store_true")
    ap.add_argument("--out", default="phys_stack"); ap.add_argument("--cv-only", action="store_true")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)
    lab = pd.read_parquet(a.labels); lab = lab[lab.n_diag_left_videos > 0]
    st_tok = v2.load_tokens(a.sten_tok, pd.concat([pd.read_parquet(f) for f in a.sten_videos]))
    Ls = labels(list(st_tok)); Ls = Ls[Ls.Split.isin(a.sten_splits.split(","))]
    pv = pd.concat([pd.read_parquet(f) for f in a.phys_videos]); pv = pv[pv.StudyInstanceUID.isin(lab.StudyInstanceUID)]
    tv = pd.read_parquet(a.test_videos); tv = tv[tv.StudyInstanceUID.isin(lab.StudyInstanceUID)]
    p_tok = {**v2.load_tokens(a.phys_tok, pv)}; t_tok = v2.load_tokens(a.test_tok, tv)
    tr = lab[(lab.Split != "test") & lab.StudyInstanceUID.isin(p_tok)].reset_index(drop=True)
    te = lab[(lab.Split == "test") & lab.StudyInstanceUID.isin(t_tok)].reset_index(drop=True)
    tr_u, te_u = tr.StudyInstanceUID.unique(), te.StudyInstanceUID.unique()
    # Stage A
    A_tr = pd.DataFrame(index=tr_u); A_te = pd.DataFrame(index=te_u)
    for s in SEGS:
        Xs = v2.design(st_tok, {}, Ls.index, s); ys = Ls[f"{s}_stenosis"].fillna(0).values
        A_te[s] = ridge().fit(Xs, ys).predict(v2.design(t_tok, {}, te_u, s))
        Xp = v2.design(p_tok, {}, tr_u, s); full = ridge().fit(Xs, ys); A_tr[s] = full.predict(Xp)
        overlap = np.isin(tr_u, Ls.index)
        if overlap.any():  # out-of-fold for studies that were in stage-A training
            pos = {u: i for i, u in enumerate(Ls.index)}
            for f_tr, f_va in GroupKFold(5).split(Xs, ys, Ls.patient_id_anon):
                va_u = set(Ls.index[f_va]); sel = np.array([u in va_u for u in tr_u])
                if sel.any(): A_tr.loc[tr_u[sel], s] = ridge().fit(Xs[f_tr], ys[f_tr]).predict(Xp[sel])
        print(s, "stage A trained on", len(Ls), "studies; overlap OOF", int(overlap.sum()), flush=True)
    for A in (A_tr, A_te): A["max_lad"] = A[["prox_lad", "mid_lad", "dist_lad"]].max(1); A["sum_lad"] = A[["prox_lad", "mid_lad", "dist_lad"]].clip(lower=0).sum(1)
    # LAD geometry
    def geo(dirs, uids):
        g = load_features(dirs); g = g[g.StudyInstanceUID.isin(uids)].reset_index(drop=True)
        t, _ = study_table(g); cols = [f"{c}_{k}" for c in LAD_CLS for k in GEO]
        return t.reindex(index=uids, columns=cols)
    G_tr, G_te = geo(a.phys_geo, tr_u), geo(a.test_geo, te_u)
    def build(df, A, G):
        X = pd.concat([A.loc[df.StudyInstanceUID].reset_index(drop=True), G.loc[df.StudyInstanceUID].reset_index(drop=True)], axis=1)
        X["is_ffr"] = (df.kind == "FFR").values.astype(float)
        return X.fillna(-1)
    Xtr, Xte = build(tr, A_tr, G_tr), build(te, A_te, G_te)
    if a.clinical:
        P = "/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2017-2024_VIDEO_LEVEL_with_status_and_split.parquet"
        c = pd.read_parquet(P, columns=["StudyInstanceUID", "PatientAge", "sex", "DIABETES_HISTORY"]).drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID")
        for X, df in ((Xtr, tr), (Xte, te)):
            cc = c.reindex(df.StudyInstanceUID)
            X["age"] = pd.to_numeric(cc.PatientAge.astype(str).str.extract(r"(\d+)")[0], errors="coerce").fillna(65).values
            X["male"] = cc.sex.astype(str).str.upper().str.startswith("M").astype(float).values
            X["diabetes"] = pd.to_numeric(cc.DIABETES_HISTORY, errors="coerce").fillna(0).values
    ytr = tr.abnormal.values
    best, bs = None, -1
    for C in [0.001, 0.01, 0.1, 1]:
        oof = np.zeros(len(tr))
        for f_tr, f_va in GroupKFold(5).split(Xtr, ytr, tr.patient_id_anon):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(Xtr.values[f_tr], ytr[f_tr]); oof[f_va] = m.predict_proba(Xtr.values[f_va])[:, 1]
        auc = roc_auc_score(ytr, oof); print(f"C={C} cv AUROC {auc:.3f}", flush=True)
        if auc > bs: best, bs = C, auc
    print("chosen C", best, "cv AUROC", round(bs, 3), "features", list(Xtr.columns)[:12], "...", flush=True)
    if a.cv_only: return
    m = make_pipeline(StandardScaler(), LogisticRegression(C=best, max_iter=5000)).fit(Xtr.values, ytr)
    te["pred"] = m.predict_proba(Xte.values)[:, 1]; rng = np.random.default_rng(0); res = {}
    for k in ["FFR", "iFR", "both"]:
        s = te if k == "both" else te[te.kind == k]; y, p = s.abnormal.values, s.pred.values
        boots = [roc_auc_score(y[i], p[i]) for i in (rng.integers(0, len(s), len(s)) for _ in range(1000)) if 0 < y[i].sum() < len(i)]
        res[k] = dict(n=len(s), auroc=roc_auc_score(y, p), ci=np.percentile(boots, [2.5, 97.5]).round(3).tolist()); print(k, res[k], flush=True)
    te.to_parquet(out / "test_predictions.parquet"); pd.DataFrame(res).T.assign(cv_auroc=bs, C=best).to_csv(out / "test_metrics.csv")
    pd.Series(m[-1].coef_[0], index=Xtr.columns).to_csv(out / "coefficients.csv")


if __name__ == "__main__":
    main()
