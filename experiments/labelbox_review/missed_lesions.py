"""Missed lesions in the Labelbox DeepCORO report review (Review B single + Review A A/B), against the cath report.

Reference = cath report stenosis per segment (2b parquet). A reference lesion (>=50%, any segment incl. left main) is
'omitted' when the reviewed report does not mention that segment. Reports are grouped by the raters' 'clinically
significant MISSED FINDING' answer (any rater Yes). For each omitted lesion we also record DeepCORO-CLIP zcb8cu0l's
predicted severity and >=70% probability, and derive per-segment CLIP >=70%-probability thresholds that would recover reference
>=70% lesions (sensitivity vs false-positive rate on the same studies)."""
import json, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
sys.path.insert(0, "../step1")
from baseline_clip import load_with_labels, SEGS

d = pd.read_parquet("reports_parsed.parquet"); clip = load_with_labels().drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID")
GROUP = {"left_main": "Left main", "prox_lad": "Prox/mid LAD", "mid_lad": "Prox/mid LAD", "prox_lcx": "Prox/mid LCX", "mid_lcx": "Prox/mid LCX",
         "prox_rca": "Prox/mid RCA", "mid_rca": "Prox/mid RCA", "dist_lad": "Distal", "dist_lcx": "Distal", "dist_rca": "Distal", "pda": "Distal",
         "posterolateral": "Distal", "D1": "Branches", "D2": "Branches", "om1": "Branches", "om2": "Branches", "bx": "Branches", "lvp": "Branches"}
rows = []
for r in d.itertuples():
    ans = json.loads(r.answers); key = "Clinically significant MISSED FINDING / omission?" if r.which == "single" else f"{r.which}: clinically significant MISSED FINDING / omission?"
    votes = [a.get(key) for a in ans if a.get(key)]
    if not votes: continue
    flagged = any(v == "Yes" for v in votes); rep = json.loads(r.report); c = clip.loc[r.uid]
    for s in SEGS:
        ref = c[f"{s}_stenosis"]
        if pd.isna(ref) or ref < 50: continue
        rows.append(dict(project=r.project, which=r.which, uid=r.uid, flagged=flagged, n_yes=sum(v == "Yes" for v in votes), n_votes=len(votes), segment=s,
                         group=GROUP[s], ref=ref, mentioned=s in rep, reported_bin=rep.get(s), clip_sev=c[f"{s}_stenosis_pred"],
                         clip_p70=c.get(f"{s}_stenosis_binary_pred", np.nan)))
L = pd.DataFrame(rows); L["omitted"] = ~L.mentioned; L.to_csv("reference_lesions.csv", index=False)
rep_level = L.groupby(["project", "which", "uid"]).agg(flagged=("flagged", "first"), omitted_any=("omitted", "any")).reset_index()
print("reports with >=1 reference lesion >=50%:", len(rep_level), "| flagged missed:", rep_level.flagged.mean().round(3))
print("P(flagged | report omits a >=50% reference lesion):", rep_level[rep_level.omitted_any].flagged.mean().round(3),
      " vs no omission:", rep_level[~rep_level.omitted_any].flagged.mean().round(3))
om = L[L.omitted & L.flagged]
print("\nOmitted reference lesions in flagged reports, by segment group (reference severity):")
print(om.groupby("group").ref.describe()[["count", "25%", "50%", "75%", "max"]].round(0).to_string())
print("\nLeft main reference lesions:"); lm = L[L.segment == "left_main"]
print(lm.groupby(["flagged", "omitted"]).agg(n=("ref", "size"), ref_median=("ref", "median"), clip_sev_median=("clip_sev", "median"), clip_p70_median=("clip_p70", "median")).round(2).to_string())

# Thresholds: on every reviewed study, per segment group, CLIP severity cut-off needed to catch reference >=70% (LM >=50%) lesions.
studies = d.uid.unique(); T = []
for s in SEGS:
    y = clip.loc[studies, f"{s}_stenosis"].fillna(0).values; p = clip.loc[studies, f"{s}_stenosis_binary_pred"].values; thr = 50 if s == "left_main" else 70
    for t in np.round(np.arange(0.02, 0.99, 0.02), 2):
        pos = y >= thr
        T.append(dict(segment=s, group=GROUP[s], t=t, tp=((p >= t) & pos).sum(), fn=((p < t) & pos).sum(), fp=((p >= t) & ~pos).sum(), tn=((p < t) & ~pos).sum()))
T = pd.DataFrame(T).groupby(["group", "t"])[["tp", "fn", "fp", "tn"]].sum().reset_index()
T["sens"] = T.tp / (T.tp + T.fn); T["fpr"] = T.fp / (T.fp + T.tn)
best = []
for g, x in T.groupby("group"):
    for target in (0.8, 0.9):
        ok = x[x.sens >= target]; row = ok.iloc[-1] if len(ok) else x.iloc[0]  # highest threshold still reaching the target
        best.append(dict(group=g, target_sens=target, clip_threshold=row.t, sens=round(row.sens, 3), fpr=round(row.fpr, 3), n_pos=int(row.tp + row.fn)))
B = pd.DataFrame(best); B.to_csv("clip_thresholds.csv", index=False); print("\nCLIP >=70% probability threshold to recover reference >=70% (LM >=50%) lesions:\n", B.to_string(index=False))
# Missed lesions vs CLIP severity, figure
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
for k, (name, sub) in enumerate([("flagged reports: omitted", L[L.flagged & L.omitted]), ("flagged reports: mentioned", L[L.flagged & ~L.omitted]), ("not flagged", L[~L.flagged])]):
    ax[0].hist(sub.ref, bins=np.arange(45, 105, 5), alpha=0.5, label=f"{name} (n={len(sub)})")
ax[0].set_xlabel("reference stenosis %"); ax[0].set_ylabel("lesions"); ax[0].legend(fontsize=8); ax[0].set_title("Reference severity of lesions >=50%")
for om_, col in [(True, "tab:red"), (False, "tab:blue")]:
    sub = L[L.omitted == om_]; ax[1].scatter(sub.ref + np.random.uniform(-1.5, 1.5, len(sub)), sub.clip_sev, s=10, alpha=0.5, c=col, label="omitted by report" if om_ else "mentioned")
ax[1].axhline(30, ls="--", c="grey"); ax[1].set_xlabel("reference stenosis %"); ax[1].set_ylabel("CLIP predicted severity %"); ax[1].legend(fontsize=8)
ax[1].set_title("Lesions omitted by the reviewed report vs CLIP prediction")
for g, x in T.groupby("group"): ax[2].plot(x.fpr, x.sens, marker=".", label=g)
ax[2].set_xlabel("false-positive rate"); ax[2].set_ylabel("sensitivity (ref >=70%, LM >=50%)"); ax[2].legend(fontsize=8); ax[2].set_title("CLIP >=70% probability threshold sweep")
fig.tight_layout(); fig.savefig("missed_lesions.png", dpi=120)
import wandb
run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="labelbox-review", name="missed-lesion-thresholds")
run.log({"missed_lesions": wandb.Image("missed_lesions.png"), "thresholds": wandb.Table(dataframe=B),
         "omitted_by_group": wandb.Table(dataframe=om.groupby("group").ref.describe().reset_index())}); print(run.url); run.finish()
