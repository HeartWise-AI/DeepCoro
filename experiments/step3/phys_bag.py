"""Step 5: LAD FFR/iFR head on the single 18-segment study model's own LAD-territory segment vectors (bag_features.py).
Image-only, one network (frozen trunk + this head).

Per study: pooled bag vectors of left main, prox/mid/dist LAD, D1, D2 (6 x 1024), the model's severity and >=70%
outputs for those segments, plus the FFR/iFR modality flag. Feature sets and regularisation are chosen by 5-fold
patient-grouped CV on the train/val rows; test is scored once with a patient bootstrap CI."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

G = ["left_main", "prox_lad", "mid_lad", "dist_lad", "D1", "D2"]
lab = pd.read_parquet("../step1/lad_physiology_labels.parquet"); lab = lab[lab.n_diag_left_videos > 0]


def table(f):
    z = np.load(f, allow_pickle=True); out = {}
    for u, g, x, s, b in zip(z["uid"], z["group"], z["feat"], z["sev"], z["bin"]): out.setdefault(u, {})[g] = (x, s, b)
    return out


def design(tab, rows, kind):
    X = []
    for u in rows.StudyInstanceUID:
        d = tab.get(u, {}); feat = np.concatenate([d[g][0] if g in d else np.zeros(1024) for g in G])
        out = np.array([d[g][1] / 100 if g in d else 0 for g in G] + [d[g][2] if g in d else 0 for g in G])
        X.append(feat if kind == "feat" else out if kind == "out" else np.concatenate([feat, out * 10]))
    return np.c_[np.array(X), rows.kind.eq("FFR").values]


tr_t, te_t = table("bagfeat_all18w_c/trainval.npz"), table("bagfeat_all18w_c/test.npz")
tr = lab[(lab.Split != "test") & lab.StudyInstanceUID.isin(tr_t)].reset_index(drop=True); te = lab[(lab.Split == "test") & lab.StudyInstanceUID.isin(te_t)].reset_index(drop=True)
y, yt = tr.abnormal.values, te.abnormal.values; print("train rows", len(tr), "test rows", len(te), flush=True)
best = (-1,)
for kind in ["out", "feat", "both"]:
    Xtr = design(tr_t, tr, kind)
    for n in ([None] if kind == "out" else [16, 32, 64]):
        for C in [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1]:
            mk = lambda: make_pipeline(*([StandardScaler()] + ([PCA(n, random_state=0)] if n else []) + [LogisticRegression(C=C, max_iter=5000, class_weight="balanced")]))
            oof = np.zeros(len(tr))
            for a, b in GroupKFold(5).split(Xtr, y, tr.patient_id_anon): oof[b] = mk().fit(Xtr[a], y[a]).predict_proba(Xtr[b])[:, 1]
            auc = roc_auc_score(y, oof)
            if auc > best[0]: best = (auc, kind, n, C, mk)
    print(kind, "best cv so far", round(best[0], 3), best[1:4], flush=True)
auc, kind, n, C, mk = best; print("chosen", kind, n, C, "cv AUROC", round(auc, 3), flush=True)
p = mk().fit(design(tr_t, tr, kind), y).predict_proba(design(te_t, te, kind))[:, 1]
pid = te.patient_id_anon.values; up = np.unique(pid); idx = {u: np.where(pid == u)[0] for u in up}; rng = np.random.default_rng(0); bs = []
for _ in range(1000):
    i = np.concatenate([idx[u] for u in rng.choice(up, len(up))])
    if 0 < yt[i].sum() < len(i): bs.append(roc_auc_score(yt[i], p[i]))
a_ = roc_auc_score(yt, p); lo, hi = np.percentile(bs, [2.5, 97.5])
res = dict(cv_auroc=auc, kind=kind, pca=n, C=C, test_auroc=a_, lo=lo, hi=hi, n_test=len(te),
           auroc_ffr=roc_auc_score(yt[te.kind.eq("FFR")], p[te.kind.eq("FFR")]), auroc_ifr=roc_auc_score(yt[te.kind.eq("iFR")], p[te.kind.eq("iFR")]))
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
f, t, _ = roc_curve(yt, p); fig, ax = plt.subplots(figsize=(5.5, 5)); ax.plot(f, t, label=f"single model, LAD segment vectors: {a_:.3f} ({lo:.2f}-{hi:.2f})")
ax.plot([0, 1], [0, 1], c="grey", lw=0.5); ax.legend(fontsize=8, loc="lower right"); ax.set_xlabel("1 - specificity"); ax.set_ylabel("Sensitivity")
ax.set_title(f"LAD FFR/iFR image-only, test n={len(te)}"); fig.tight_layout(); fig.savefig("phys_bag_roc.png", dpi=130)
pd.DataFrame([res]).to_csv("phys_bag_metrics.csv", index=False); te.assign(pred=p).to_parquet("phys_bag_test_predictions.parquet")
import wandb
run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step5-physiology", name="phys-single-model-lad-bags")
run.log({"roc": wandb.Image("phys_bag_roc.png")}); run.summary.update(res); print(run.url); run.finish()
