"""Per-segment ICC between predicted and reported stenosis % on the test split.

ICC(A,1): two-way, absolute agreement, single measure (McGraw & Wong), which penalises bias and a compressed scale.
ICC(C,1): two-way, consistency, which ignores a constant offset but not a scale mismatch. 95% CIs from 1,000
patient-level bootstrap resamples. Models: DeepCORO-CLIP zcb8cu0l (Run 1), v2 heads (Run 9, all 18 segments) and the
single two-pass study model on tracked crops (Run 22, ft_mil3_a, 4 distal segments), on the studies all three share.
Missing study predictions of the crop model are 0, as in its Pearson r."""
import ast, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from scipy.stats import pearsonr
sys.path.insert(0, "../step1")
from baseline_clip import CSV, LABELS, SEGS
from fit_heads import labels


def icc(y, p):
    X = np.c_[y, p]; n, k = X.shape; gm = X.mean()
    msr = k * ((X.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((X.mean(0) - gm) ** 2).sum() / (k - 1)
    mse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n), (msr - mse) / (msr + (k - 1) * mse)


te = pd.read_parquet("test_videos.parquet"); L = labels(list(te.StudyInstanceUID.unique()))
clip = pd.read_csv(CSV); clip["FileName"] = clip.video_name.map(lambda s: ast.literal_eval(s)[0])
clip = clip.merge(pd.read_parquet(LABELS, columns=["FileName", "StudyInstanceUID"]), on="FileName").drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID")
heads = pd.read_parquet("heads_v2_valtrx/test_predictions.parquet")
mil = pd.read_parquet("ft_mil3_a/test_video_preds.parquet")
uids = L.index.intersection(clip.index).intersection(heads.index); L = L.loc[uids]
pid = L.patient_id_anon.values; up = np.unique(pid); idx = {u: np.where(pid == u)[0] for u in up}; rng = np.random.default_rng(0)
B = [np.concatenate([idx[u] for u in rng.choice(up, len(up))]) for _ in range(1000)]
preds = {"CLIP (Run 1)": lambda s: clip.loc[uids, f"{s}_stenosis_pred"].values,
         "v2 heads (Run 9)": lambda s: heads.loc[uids, f"{s}_sev"].values,
         "Single crop study model (Run 22)": lambda s: mil[mil.group == s].set_index("uid").pred_sev.reindex(uids).fillna(0).values if s in set(mil.group) else None}
rows = []
for s in SEGS:
    y = L[f"{s}_stenosis"].fillna(0).values
    for name, f in preds.items():
        p = f(s)
        if p is None: continue
        a, c = icc(y, p); bs = np.array([icc(y[i], p[i]) for i in B])
        rows.append(dict(segment=s, model=name, n=len(y), icc_a=a, icc_a_lo=np.percentile(bs[:, 0], 2.5), icc_a_hi=np.percentile(bs[:, 0], 97.5),
                         icc_c=c, icc_c_lo=np.percentile(bs[:, 1], 2.5), icc_c_hi=np.percentile(bs[:, 1], 97.5), pearson=pearsonr(y, p)[0],
                         mean_true=y.mean(), mean_pred=p.mean(), sd_true=y.std(), sd_pred=p.std()))
res = pd.DataFrame(rows); res.to_csv("icc_test.csv", index=False)
pd.set_option("display.width", 250); print(res.round(3).to_string(index=False))
fig, ax = plt.subplots(figsize=(13, 5)); x = np.arange(len(SEGS)); w = 0.27
for j, name in enumerate(preds):
    d = res[res.model == name].set_index("segment").reindex(SEGS)
    ax.bar(x + (j - 1) * w, d.icc_a, w, yerr=[d.icc_a - d.icc_a_lo, d.icc_a_hi - d.icc_a], capsize=2, label=name)
ax.axhline(0.5, c="grey", ls="--", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(SEGS, rotation=45, ha="right"); ax.set_ylabel("ICC(A,1), predicted vs reported %")
ax.set_title(f"Per-segment ICC (absolute agreement), test n={len(uids)} studies, patient-bootstrap 95% CI"); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig("icc_test.png", dpi=120)
import wandb
run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step3-seg-aware", name="icc-test")
run.log({"icc": wandb.Image("icc_test.png"), "icc_table": wandb.Table(dataframe=res)}); print(run.url); run.finish()
