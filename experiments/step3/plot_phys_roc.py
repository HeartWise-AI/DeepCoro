"""ROC curves for LAD FFR/iFR models on the test split, with bootstrap CIs; logs to W&B."""
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

RUNS = {"Tokens (PCA-free logistic)": "phys_v2_full", "Stacked severity + geometry": "phys_stack_full",
        "Stacked + clinical": "phys_stack_full_clin"}

def boot(y, p, n=2000, seed=0):
    r = np.random.default_rng(seed); s = []
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): s.append(roc_auc_score(y[i], p[i]))
    return np.percentile(s, [2.5, 97.5])

fig, axes = plt.subplots(1, 2, figsize=(11, 5)); rows = []
ref = pd.read_parquet("phys_v2_full/test_predictions.parquet")
ref["report_max"] = ref[["prox_lad_stenosis", "mid_lad_stenosis", "dist_lad_stenosis"]].max(axis=1)
curves = {k: pd.read_parquet(f"{v}/test_predictions.parquet") for k, v in RUNS.items()}
curves["Report max LAD stenosis (reference)"] = ref.assign(pred=ref.report_max)
for ax, kinds, title in [(axes[0], ["FFR", "iFR"], "FFR + iFR"), (axes[1], ["FFR"], "FFR only")]:
    for name, d in curves.items():
        d = d[d.kind.isin(kinds)].dropna(subset=["pred"]); y, p = d.abnormal.values.astype(int), d.pred.values
        auc = roc_auc_score(y, p); lo, hi = boot(y, p); fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, ls="--" if "reference" in name else "-", label=f"{name}: {auc:.3f} ({lo:.2f}-{hi:.2f})")
        rows.append(dict(subset=title, model=name, n=len(y), auroc=auc, lo=lo, hi=hi))
    ax.plot([0, 1], [0, 1], c="grey", lw=0.5); ax.axhline(0, c="w")
    ax.set_title(f"LAD {title} (test, n={len(d)})"); ax.set_xlabel("1 - specificity"); ax.set_ylabel("Sensitivity"); ax.legend(fontsize=7, loc="lower right")
fig.suptitle("LAD physiology: abnormal FFR<=0.80 / iFR<=0.89 (goal AUROC >= 0.75)"); fig.tight_layout()
fig.savefig("phys_roc.png", dpi=130); res = pd.DataFrame(rows); res.to_csv("phys_roc.csv", index=False); print(res.round(3).to_string())
if "--wandb" in sys.argv:
    import wandb
    run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step5-physiology", name="phys-full-roc")
    run.log({"roc": wandb.Image("phys_roc.png"), "results": wandb.Table(dataframe=res)}); print(run.url); run.finish()
