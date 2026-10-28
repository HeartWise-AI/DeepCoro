"""Patient-grouped 5-fold CV of the study-level heads on train studies (no test data touched)."""
import sys
import numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from fit_heads import SEGS, labels, load_features, seg_columns, study_table, thr, fit_predict

dirs = sys.argv[1].split(","); segs = sys.argv[2].split(",") if len(sys.argv) > 2 else SEGS
df = load_features(dirs)
uids = df.StudyInstanceUID.unique(); lab = labels(uids); lab = lab[lab.Split.isin(["train", "val"])]
folds = GroupKFold(5).split(lab.index, groups=lab.patient_id_anon)
pred = {s: pd.Series(np.nan, index=lab.index) for s in segs}; predb = {s: pd.Series(np.nan, index=lab.index) for s in segs}
for k, (tr, te) in enumerate(folds):
    # PCA is fit inside the fold on training studies only.
    dtr = df[df.StudyInstanceUID.isin(lab.index[tr])].reset_index(drop=True); dte = df[df.StudyInstanceUID.isin(lab.index[te])].reset_index(drop=True)
    Ttr, pcas = study_table(dtr); Tte, _ = study_table(dte, pcas); Tte = Tte.reindex(columns=Ttr.columns)
    Ltr = lab.loc[Ttr.index]
    for s in segs:
        cols = seg_columns(Ttr, s); y = Ltr[f"{s}_stenosis"].fillna(0).values
        pred[s].loc[Tte.index] = np.clip(fit_predict(Ttr[cols].values, y, Tte[cols].values, "reg"), 0, 100)
        predb[s].loc[Tte.index] = fit_predict(Ttr[cols].values, (y >= thr(s)).astype(int), Tte[cols].values, "clf")
rows = []
for s in segs:
    m = pred[s].notna(); y = lab.loc[m, f"{s}_stenosis"].fillna(0); b = (y >= thr(s)).astype(int)
    rows.append(dict(segment=s, n=int(m.sum()), pearson=pearsonr(y, pred[s][m])[0],
                     auroc=roc_auc_score(b, predb[s][m]) if 0 < b.sum() < len(b) else np.nan, prev=b.mean()))
r = pd.DataFrame(rows); print(r.round(3).to_string()); print("macro AUROC", r.auroc.mean().round(4))
