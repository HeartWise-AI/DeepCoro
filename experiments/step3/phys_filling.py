"""Step 5: LAD FFR/iFR with contrast filling-time features (filling.py) added to the image-token model (Run 7). Image-only.

Per video, from the per-frame class areas: opacification onset of the left main / proximal LAD, time (s) for the mid
and distal LAD and the diagonals to reach 30% of their own maximum area relative to that onset, time to peak, washout
(peak to 50%), distal/proximal LAD maximum area ratio and normalised distal LAD area under the curve. Per study: median
over its left-coronary videos plus the number of videos. A logistic model on these features (out-of-fold on train,
patient-grouped) is combined with the Run 7 out-of-fold logit and the modality flag; test is scored once."""
import glob
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEG = {"lm": [5], "plad": [6], "mlad": [7], "dlad": [8], "diag": [9, 10, 11, 12]}


def video_feats(c, fps):
    fps = fps if 5 <= fps <= 60 else 15.0; A = {k: c[:, v].sum(1).astype(float) for k, v in SEG.items()}; tot = c[:, 1:26].sum(1).astype(float)
    def t_reach(x, q=0.3):
        if x.max() <= 50: return np.nan
        return float(np.argmax(x >= q * x.max()))
    t0 = np.nanmin([t_reach(A["lm"]), t_reach(A["plad"]), t_reach(tot, 0.2)])
    f = {f"t_{k}": (t_reach(A[k]) - t0) / fps for k in ["mlad", "dlad", "diag"]}
    pk = int(np.argmax(tot)); after = np.where(tot[pk:] <= 0.5 * tot[pk])[0]
    f |= dict(t_peak=(pk - t0) / fps, washout=(after[0] / fps) if len(after) else np.nan, n_frames=len(c) / fps,
              dlad_plad=A["dlad"].max() / max(A["plad"].max(), 1), dlad_auc=A["dlad"].sum() / max(A["plad"].sum(), 1),
              dlad_present=float(A["dlad"].max() > 50), lad_max=(A["plad"] + A["mlad"] + A["dlad"]).max() / max(tot.max(), 1))
    return f


rows = []
for fn in glob.glob("filling_v1/*.npz"):
    z = np.load(fn, allow_pickle=True)
    if len(z["counts"]) >= 10: rows.append(dict(uid=str(z["uid"]), **video_feats(z["counts"], float(z["fps"]))))
V = pd.DataFrame(rows); S = V.groupby("uid").median(); S["n_videos"] = V.groupby("uid").size(); S = S.fillna(S.median())
FEATS = list(S.columns); print("videos", len(V), "studies", len(S), flush=True)
tr = pd.read_parquet("phys_v2_full/train_oof.parquet"); te = pd.read_parquet("phys_v2_full/test_predictions.parquet")
for d in (tr, te):
    for k in FEATS: d[k] = d.StudyInstanceUID.map(S[k]).fillna(S[k].median())
y, yt = tr.abnormal.values, te.abnormal.values
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
Xf = lambda d: np.c_[d[FEATS].values, d.kind.eq("FFR")]
best = (-1,)
for C in [1e-3, 1e-2, 1e-1, 1]:
    oof = np.zeros(len(tr))
    for a, b in GroupKFold(5).split(tr, y, tr.patient_id_anon):
        oof[b] = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced")).fit(Xf(tr.iloc[a]), y[a]).predict_proba(Xf(tr.iloc[b]))[:, 1]
    auc = roc_auc_score(y, oof); print(f"filling-only C={C} cv {auc:.3f}", flush=True)
    if auc > best[0]: best = (auc, C, oof)
cv_f, C, oof_f = best
mf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced")).fit(Xf(tr), y); te["fill"] = mf.predict_proba(Xf(te))[:, 1]; tr["fill"] = oof_f
Z = lambda d, p: np.c_[lg(p), lg(d.fill), d.kind.eq("FFR")]
cv_c = np.zeros(len(tr))
for a, b in GroupKFold(5).split(tr, y, tr.patient_id_anon):
    cv_c[b] = LogisticRegression().fit(Z(tr.iloc[a], tr.oof.values[a]), y[a]).predict_proba(Z(tr.iloc[b], tr.oof.values[b]))[:, 1]
print("combo cv", round(roc_auc_score(y, cv_c), 3), "tokens-only cv", round(roc_auc_score(y, tr.oof), 3), flush=True)
te["combo"] = LogisticRegression().fit(Z(tr, tr.oof.values), y).predict_proba(Z(te, te.pred.values))[:, 1]
pid = te.patient_id_anon.values; up = np.unique(pid); idx = {u: np.where(pid == u)[0] for u in up}; rng = np.random.default_rng(0)
B = [np.concatenate([idx[u] for u in rng.choice(up, len(up))]) for _ in range(1000)]; res = []; fig, ax = plt.subplots(figsize=(6, 5.5))
for col, name in [("pred", "Image tokens (Run 7)"), ("fill", "Filling-time features"), ("combo", "Tokens + filling time")]:
    p = te[col].values; a_ = roc_auc_score(yt, p); lo, hi = np.percentile([roc_auc_score(yt[i], p[i]) for i in B if 0 < yt[i].sum() < len(i)], [2.5, 97.5])
    f, t, _ = roc_curve(yt, p); ax.plot(f, t, label=f"{name}: {a_:.3f} ({lo:.2f}-{hi:.2f})"); res.append(dict(model=name, auroc=a_, lo=lo, hi=hi))
ax.plot([0, 1], [0, 1], c="grey", lw=0.5); ax.legend(fontsize=8, loc="lower right"); ax.set_xlabel("1 - specificity"); ax.set_ylabel("Sensitivity")
ax.set_title(f"LAD FFR/iFR image-only, test n={len(te)}"); fig.tight_layout(); fig.savefig("phys_filling_roc.png", dpi=130)
res = pd.DataFrame(res); print(res.round(3).to_string(), flush=True); res.to_csv("phys_filling_metrics.csv", index=False)
print("filling feature univariate train AUROC:", {k: round(roc_auc_score(y, tr[k]), 3) for k in FEATS}, flush=True)
import wandb
run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step5-physiology", name="phys-filling-time")
run.log({"roc": wandb.Image("phys_filling_roc.png"), "results": wandb.Table(dataframe=res)}); print(run.url); run.finish()
