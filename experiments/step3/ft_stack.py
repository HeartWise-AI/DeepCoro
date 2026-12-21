"""Combine the distal fine-tuned crop model(s) (finetune_distal.py) with the v2 ridge head, fitted on val.

The fine-tuned model never trained on val, and the ridge head enters as 5-fold out-of-fold predictions on val, so
a linear combination fitted on val is scored once on test. Also reports each component alone, the stenosis-present
subset, a scatter plot, and logs to W&B."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score
from distal_gb import stage_a
from fit_heads import labels, load_features, study_table
from fit_heads_v2 import design, fit, load_tokens

dirs = sys.argv[1:]; ft = dirs[0] if len(dirs) == 1 else "ft_distal_ens"; GROUPS = sorted(set(pd.concat([pd.read_parquet(f"{d}/test_video_preds.parquet", columns=["group"]) for d in dirs]).group))
trv, tev = pd.read_parquet("val_videos.parquet"), pd.read_parquet("test_videos.parquet")
tr, te = load_tokens(["cache_val.npz"], trv), load_tokens(["cache_test.npz"], tev)
gtr, pcas = study_table(load_features(["feats_v1_val"]).reset_index(drop=True)); gte, _ = study_table(load_features(["feats_v1_test"]).reset_index(drop=True), pcas)
Ltr = labels(list(tr)); Ltr = Ltr[Ltr.Split == "val"]; Lte = labels(list(te))
# Second ridge trained on the 8k train-extra studies only: it never saw val, so its val predictions are honest.
xv = pd.read_parquet("train_extra_videos.parquet"); xt = load_tokens(["cache_trainx.npz"], xv)
gx, pcx = study_table(load_features(["feats_v1_trainx"]).reset_index(drop=True))
gv2, _ = study_table(load_features(["feats_v1_val"]).reset_index(drop=True), pcx); gt2, _ = study_table(load_features(["feats_v1_test"]).reset_index(drop=True), pcx)
Lx = labels(list(xt)); Lx = Lx[Lx.Split == "train"]
Path(ft).mkdir(exist_ok=True)  # several runs: rows are pooled, so the study mean averages the runs
pv = pd.concat([pd.read_parquet(f"{d}/val_video_preds.parquet") for d in dirs]); pt = pd.concat([pd.read_parquet(f"{d}/test_video_preds.parquet") for d in dirs])


def ftfeat(p, L, g):
    p = p[p.group == g].groupby("uid").pred_sev
    return pd.DataFrame({"ft_mean": p.mean(), "ft_max": p.max(), "has": 1.0}).reindex(L.index).fillna(0)


rows = []; fig, ax = plt.subplots(1, len(GROUPS), figsize=(5.5 * len(GROUPS), 5)); ax = np.atleast_1d(ax)
for k, g in enumerate(GROUPS):
    oof, base_te = stage_a(tr, gtr, te, gte, Ltr, Lte, g)
    mx, _, _ = fit(design(xt, gx, Lx.index, g), Lx[f"{g}_stenosis"].fillna(0).values, Lx.patient_id_anon.values, "reg")
    bx_v, bx_t = mx.predict(design(tr, gv2, Ltr.index, g)), mx.predict(design(te, gt2, Lte.index, g))
    Xv = ftfeat(pv, Ltr, g).assign(base=oof, base_trainx=bx_v); Xt = ftfeat(pt, Lte, g).assign(base=base_te, base_trainx=bx_t)
    y, yt = Ltr[f"{g}_stenosis"].fillna(0).values, Lte[f"{g}_stenosis"].fillna(0).values
    m = LinearRegression().fit(Xv.values, y); comb = m.predict(Xt.values); pos = yt > 0
    row = dict(segment=g, r_base=pearsonr(yt, base_te)[0], r_base_trainx=pearsonr(yt, bx_t)[0], r_ft=pearsonr(yt, Xt.ft_mean)[0], r_combined=pearsonr(yt, comb)[0],
               r_combined_present=pearsonr(yt[pos], comb[pos])[0], auroc_combined=roc_auc_score(yt >= 70, comb), n=len(yt))
    rows.append(row); print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in row.items()}, flush=True)
    ax[k].scatter(yt + np.random.uniform(-2, 2, len(yt)), comb, s=4, alpha=0.3)
    ax[k].set_title(f"{g}: r={row['r_combined']:.3f} (base {row['r_base']:.3f}, fine-tuned {row['r_ft']:.3f})", fontsize=9)
    ax[k].set_xlabel("reported stenosis %"); ax[k].set_ylabel("predicted")
fig.tight_layout(); fig.savefig(f"{ft}/distal_scatter.png", dpi=120); res = pd.DataFrame(rows); res.to_csv(f"{ft}/test_metrics.csv", index=False)
import wandb
run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step3-seg-aware", name=f"{ft}-stack")
run.log({"scatter": wandb.Image(f"{ft}/distal_scatter.png"), "results": wandb.Table(dataframe=res)}); print(run.url); run.finish()
