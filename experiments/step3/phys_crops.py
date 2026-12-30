"""Step 5: LAD FFR/iFR with high-resolution LAD crop tokens (crops.py, groups lad and dist_lad) added to the
image-token model (phys_v2_full). Image-only.

Crop features per study come from fit_crops.crop_table (mass-weighted pooled token, mean crop token, log mass, number
of videos). A crop-only logistic model gets patient-grouped out-of-fold predictions on train; a second logistic
model combines its logit with the phys_v2_full out-of-fold logit and the modality indicator, and is scored once on test."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fit_crops import crop_table

TRV = ["../step2/pilot_videos.parquet", "phys_trainval_videos.parquet", "val_videos.parquet"]; TRC = ["crop_v1_pilot", "crop_v1_phys", "crop_v1_val"]
tr = pd.read_parquet("phys_v2_full/train_oof.parquet"); te = pd.read_parquet("phys_v2_full/test_predictions.parquet")
trv = pd.concat([pd.read_parquet(f) for f in TRV]); tev = pd.read_parquet("test_videos.parquet")


def crops(dirs, videos, uids):
    parts = []
    for g in ["lad", "dist_lad"]:
        t = crop_table(dirs, videos, g); parts.append(np.array([t.get(u, np.zeros(2050)) for u in uids]))
    return np.hstack(parts)


Xtr, Xte = crops(TRC, trv, tr.StudyInstanceUID), crops(["crop_v1_test"], tev, te.StudyInstanceUID)
print("studies with LAD crop: train", (Xtr[:, 2048] > 0).mean().round(3), "test", (Xte[:, 2048] > 0).mean().round(3), flush=True)
Xtr, Xte = np.c_[Xtr, tr.kind.eq("FFR")], np.c_[Xte, te.kind.eq("FFR")]; y = tr.abnormal.values
mk = lambda C, n: make_pipeline(StandardScaler(), PCA(n, random_state=0), LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))
best = (-1, None)
for n in [32, 64, 128]:
    for C in [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]:
        oof = np.zeros(len(tr))
        for a, b in GroupKFold(5).split(Xtr, y, tr.patient_id_anon):
            oof[b] = mk(C, n).fit(Xtr[a], y[a]).predict_proba(Xtr[b])[:, 1]
        auc = roc_auc_score(y, oof); print(f"crop pca {n} C {C} cv AUROC {auc:.3f}", flush=True)
        if auc > best[0]: best = (auc, (C, n), oof)
auc, (C, n), oof = best; print("chosen", C, n, "cv", round(auc, 3), flush=True)
te["crop"] = mk(C, n).fit(Xtr, y).predict_proba(Xte)[:, 1]; tr["crop"] = oof
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
Z = lambda d: np.c_[lg(d.pred), lg(d.crop), d.kind.eq("FFR")]
tr_ = tr.assign(pred=tr.oof)
cv_combo = np.zeros(len(tr))
for a, b in GroupKFold(5).split(tr, y, tr.patient_id_anon):
    cv_combo[b] = LogisticRegression().fit(Z(tr_.iloc[a]), y[a]).predict_proba(Z(tr_.iloc[b]))[:, 1]
print("combo cv AUROC", round(roc_auc_score(y, cv_combo), 3), flush=True)
te["combo"] = LogisticRegression().fit(Z(tr_), y).predict_proba(Z(te))[:, 1]
rng = np.random.default_rng(0); yt = te.abnormal.values; rows = []; fig, ax = plt.subplots(figsize=(6, 5.5))
for col, name in [("pred", "Image tokens (Run 7)"), ("crop", "LAD crop tokens"), ("combo", "Tokens + LAD crops")]:
    p = te[col].values; bs = [roc_auc_score(yt[i], p[i]) for i in (rng.integers(0, len(yt), len(yt)) for _ in range(1000))]
    a_ = roc_auc_score(yt, p); lo, hi = np.percentile(bs, [2.5, 97.5]); f, t, _ = roc_curve(yt, p)
    ax.plot(f, t, label=f"{name}: {a_:.3f} ({lo:.2f}-{hi:.2f})"); rows.append(dict(model=name, auroc=a_, lo=lo, hi=hi))
ax.plot([0, 1], [0, 1], c="grey", lw=0.5); ax.set_xlabel("1 - specificity"); ax.set_ylabel("Sensitivity"); ax.legend(fontsize=8, loc="lower right")
ax.set_title(f"LAD FFR/iFR image-only, test n={len(yt)}"); fig.tight_layout(); fig.savefig("phys_crops_roc.png", dpi=130)
res = pd.DataFrame(rows); print(res.round(3).to_string(), flush=True)
import wandb
run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step5-physiology", name="phys-tokens-plus-lad-crops")
run.log({"roc": wandb.Image("phys_crops_roc.png"), "results": wandb.Table(dataframe=res)}); print(run.url); run.finish()
