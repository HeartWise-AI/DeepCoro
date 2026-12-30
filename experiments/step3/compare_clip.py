"""Paired comparison of a heads run against DeepCORO-CLIP on the identical test studies (bootstrap by study),
plus figures, logged to W&B."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, wandb
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "../step1")
from baseline_clip import load_with_labels, SEGS

run_dir, name = Path(sys.argv[1]), sys.argv[2]
pred = pd.read_parquet(run_dir / "test_predictions.parquet")
clip = load_with_labels(); clip = clip[clip.status == "diagnostic"].drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID")
uids = pred.index.intersection(clip.index); pred, clip = pred.loc[uids], clip.loc[uids]
thr = lambda s: 50 if s == "left_main" else 70
rows = []; rng = np.random.default_rng(0); B = [rng.integers(0, len(uids), len(uids)) for _ in range(500)]
diffs = np.zeros(len(B)); cnt = np.zeros(len(B))
for s in SEGS:
    y = clip[f"{s}_stenosis"].values; b = (y >= thr(s)).astype(int)
    if not 0 < b.sum() < len(b): continue
    pv, pc = pred[f"{s}_bin"].values, clip[f"{s}_stenosis_binary_pred"].values
    rows.append(dict(segment=s, auroc_v2=roc_auc_score(b, pv), auroc_clip=roc_auc_score(b, pc),
                     r_v2=pearsonr(y, pred[f"{s}_sev"])[0], r_clip=pearsonr(y, clip[f"{s}_stenosis_pred"])[0], prev=b.mean()))
    for k, i in enumerate(B):
        if 0 < b[i].sum() < len(i): diffs[k] += roc_auc_score(b[i], pv[i]) - roc_auc_score(b[i], pc[i]); cnt[k] += 1
r = pd.DataFrame(rows); d = diffs / cnt
summary = dict(n_studies=len(uids), macro_auroc_v2=r.auroc_v2.mean(), macro_auroc_clip=r.auroc_clip.mean(),
               macro_diff=r.auroc_v2.mean() - r.auroc_clip.mean(), macro_diff_ci=np.percentile(d, [2.5, 97.5]).round(4).tolist())
print(r.round(3).to_string()); print(summary)
r.to_csv(run_dir / "paired_vs_clip.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5)); x = np.arange(len(r)); w = 0.4
ax[0].bar(x - w / 2, r.auroc_clip, w, label="DeepCORO-CLIP", color="#9aa5b1"); ax[0].bar(x + w / 2, r.auroc_v2, w, label=name, color="#4c78a8")
ax[0].set_ylim(0.5, 1); ax[0].set_title(f"AUROC, same {len(uids)} test studies: macro {summary['macro_auroc_clip']:.3f} vs {summary['macro_auroc_v2']:.3f}")
ax[1].bar(x - w / 2, r.r_clip, w, label="DeepCORO-CLIP", color="#9aa5b1"); ax[1].bar(x + w / 2, r.r_v2, w, label=name, color="#e45756")
ax[1].axhline(0.5, ls="--", c="k", lw=1); ax[1].set_title("Pearson r (severity); dashed = 0.5 target")
for a in ax: a.set_xticks(x); a.set_xticklabels(r.segment, rotation=70); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(run_dir / "paired_vs_clip.png", dpi=110)
fig2, ax2 = plt.subplots(1, 3, figsize=(14, 4.2))
for a, s in zip(ax2, ["dist_lad", "dist_lcx", "dist_rca"]):
    y = clip[f"{s}_stenosis"]; a.scatter(y + rng.normal(0, 1, len(y)), pred[f"{s}_sev"], s=4, alpha=0.3)
    a.set_title(f"{s}: r={pearsonr(y, pred[f'{s}_sev'])[0]:.2f} (CLIP {pearsonr(y, clip[f'{s}_stenosis_pred'])[0]:.2f})"); a.set_xlabel("reported %"); a.set_ylabel("predicted %")
fig2.tight_layout(); fig2.savefig(run_dir / "distal_scatter.png", dpi=110)
run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step3-seg-aware", name=name, job_type="eval",
                 config={"run_dir": str(run_dir)})
run.log({"paired/table": wandb.Table(dataframe=r.round(4)), "paired/fig": wandb.Image(str(run_dir / "paired_vs_clip.png")),
         "paired/distal_scatter": wandb.Image(str(run_dir / "distal_scatter.png")), **{f"summary/{k}": v for k, v in summary.items() if not isinstance(v, list)},
         **{f"r/{s}": float(r.set_index('segment').r_v2[s]) for s in ["dist_lad", "dist_lcx", "dist_rca"]}})
run.summary["macro_diff_ci"] = summary["macro_diff_ci"]; print(run.url); run.finish()
