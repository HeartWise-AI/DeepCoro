"""LAD FFR/iFR: image-token model (phys_v2_full, out-of-fold on train) combined with the cath report's max LAD
stenosis in a 3-feature logistic regression. Not image-only: report stenosis may be written after the FFR/iFR
result, so this is a reference for "image + operator estimate", not the goal model."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, wandb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve

tr = pd.read_parquet("phys_v2_full/train_oof.parquet").rename(columns={"oof": "pred"}); te = pd.read_parquet("phys_v2_full/test_predictions.parquet")
for d in (tr, te): d["rep"] = d[["prox_lad_stenosis", "mid_lad_stenosis", "dist_lad_stenosis"]].max(1).fillna(0)
X = lambda d: np.c_[np.log(d.pred / (1 - d.pred)), d.rep / 100, d.kind.eq("FFR")]
te["combo"] = LogisticRegression().fit(X(tr), tr.abnormal).predict_proba(X(te))[:, 1]
rng = np.random.default_rng(0); y = te.abnormal.values; rows = []
fig, ax = plt.subplots(figsize=(6, 5.5))
for col, name in [("pred", "Image tokens"), ("rep", "Report max LAD stenosis"), ("combo", "Image tokens + report stenosis")]:
    p = te[col].values; b = [roc_auc_score(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(1000))]
    auc = roc_auc_score(y, p); lo, hi = np.percentile(b, [2.5, 97.5]); fpr, tpr, _ = roc_curve(y, p)
    ax.plot(fpr, tpr, label=f"{name}: {auc:.3f} ({lo:.2f}-{hi:.2f})")
    rows.append(dict(model=name, auroc=auc, lo=lo, hi=hi, auroc_ffr=roc_auc_score(y[te.kind.eq("FFR")], p[te.kind.eq("FFR")]), auroc_ifr=roc_auc_score(y[te.kind.eq("iFR")], p[te.kind.eq("iFR")])))
ax.plot([0, 1], [0, 1], c="grey", lw=0.5); ax.set_xlabel("1 - specificity"); ax.set_ylabel("Sensitivity"); ax.legend(fontsize=8, loc="lower right")
ax.set_title(f"LAD FFR/iFR, test n={len(y)}"); fig.tight_layout(); fig.savefig("phys_combo_roc.png", dpi=130)
res = pd.DataFrame(rows); print(res.round(3).to_string()); te.to_parquet("phys_v2_full/test_predictions_combo.parquet")
run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step5-physiology", name="phys-tokens-plus-report")
run.log({"roc": wandb.Image("phys_combo_roc.png"), "results": wandb.Table(dataframe=res)}); print(run.url); run.finish()
