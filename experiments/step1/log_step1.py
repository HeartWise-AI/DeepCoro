"""Log Step 1 baselines (CLIP per-segment metrics, LAD physiology cohort and baselines) to W&B with figures."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, wandb
from sklearn.metrics import roc_curve, roc_auc_score
from baseline_clip import load_with_labels

out = Path("figs"); out.mkdir(exist_ok=True)
run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step1-benchmark", name="baseline-deepcoro-clip-zcb8cu0l",
                 job_type="baseline", config={"predictions": "zcb8cu0l_20260213-033432 test", "binary_threshold": "70% (LM 50%)"})
for cohort in ["all", "diagnostic"]:
    m = pd.read_csv(f"baseline_clip_metrics_{cohort}.csv")
    run.log({f"{cohort}/per_segment": wandb.Table(dataframe=m.drop(columns=["pearson_ci"]).round(4)),
             f"{cohort}/macro_auroc": m.auroc.mean(), **{f"{cohort}/pearson_{s}": m.set_index("segment").pearson[s] for s in ["dist_lad", "dist_lcx", "dist_rca"]}})
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    ax[0].bar(m.segment, m.auroc, color="#4c78a8"); ax[0].set_ylim(0.5, 1); ax[0].set_title(f"CLIP AUROC per segment ({cohort}); macro {m.auroc.mean():.3f}")
    cols = ["#e45756" if s.startswith("dist") else "#72b7b2" for s in m.segment]
    ax[1].bar(m.segment, m.pearson, color=cols); ax[1].axhline(0.5, ls="--", c="k", lw=1); ax[1].set_title("Pearson r (severity); goal >0.5 on distal (red)")
    for a in ax: a.tick_params(axis="x", rotation=70)
    fig.tight_layout(); fig.savefig(out / f"clip_per_segment_{cohort}.png", dpi=110); run.log({f"{cohort}/per_segment_fig": wandb.Image(fig)}); plt.close(fig)
c = load_with_labels(); c = c[c.status == "diagnostic"]
fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
for a, s in zip(ax, ["dist_lad", "dist_lcx", "dist_rca"]):
    a.scatter(c[f"{s}_stenosis"], c[f"{s}_stenosis_pred"], s=5, alpha=0.3)
    a.set_xlabel("reported stenosis %"); a.set_ylabel("CLIP predicted %"); a.set_title(f"{s}: r={np.corrcoef(c[f'{s}_stenosis'], c[f'{s}_stenosis_pred'])[0,1]:.2f}")
fig.suptitle("Distal severity heads: dist LAD / LCX collapsed to ~0"); fig.tight_layout(); fig.savefig(out / "clip_distal_scatter.png", dpi=110)
run.log({"diagnostic/distal_scatter": wandb.Image(fig)}); plt.close(fig)
l = pd.read_parquet("lad_physiology_labels.parquet"); l = l[l.n_diag_left_videos > 0]
run.log({"physiology/cohort": wandb.Table(dataframe=l.groupby(["kind", "Split"]).agg(n=("abnormal", "size"), abnormal=("abnormal", "mean")).reset_index().round(3))})
m = l.merge(c, on="StudyInstanceUID", suffixes=("", "_c"))
fig, ax = plt.subplots(figsize=(5, 5))
for name, f in [("CLIP max LAD pred", m[["prox_lad_stenosis_pred", "mid_lad_stenosis_pred", "dist_lad_stenosis_pred"]].max(1)),
                ("report max LAD stenosis", m[["prox_lad_stenosis", "mid_lad_stenosis", "dist_lad_stenosis"]].max(1))]:
    fpr, tpr, _ = roc_curve(m.abnormal, f); auc = roc_auc_score(m.abnormal, f); ax.plot(fpr, tpr, label=f"{name} AUROC {auc:.3f}")
    run.log({f"physiology/test_auroc_{name.replace(' ', '_')}": auc})
ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_title(f"LAD FFR/iFR abnormal, test diagnostic (n={len(m)})"); ax.legend(loc="lower right")
fig.tight_layout(); fig.savefig(out / "lad_physiology_roc_baseline.png", dpi=110); run.log({"physiology/roc": wandb.Image(fig)}); plt.close(fig)
print(run.url); run.finish()
