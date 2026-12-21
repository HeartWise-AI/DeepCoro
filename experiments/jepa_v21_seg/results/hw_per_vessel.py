"""Per-vessel and FFR/iFR figures in the HeartWise paper style (skill heartwise-figures).
Usage: hw_per_vessel.py RESULT_JSON OUT_STEM "EPOCH TEXT" CTL_KEY NEW_KEY -> OUT_STEM_segments.{png,pdf}, OUT_STEM_pressure.{png,pdf}"""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/root/.claude/skills/heartwise-figures"); import hw_figures as hw
res, stem, when, ctl, new = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
SPLIT = {"val": "validation", "test": "held-out test"}[res.get("split", "val")]
M = res["models"]; hw.apply_style()
names = {"v19": "v19.2 (production)", ctl: sys.argv[6] if len(sys.argv) > 6 else "Control: retrained, old masks",
         new: sys.argv[7] if len(sys.argv) > 7 else "New: new masks + crop fix"}
colors = {names["v19"]: hw.REF, names[ctl]: hw.TEAL, names[new]: hw.OURS}
def series(keys):
    out = {}
    for m in ("v19", ctl, new):
        v = [M[m].get(k) for k in keys]
        g = lambda e, i: e["ci"][i] if isinstance(e, dict) and e["point"] == e["point"] else np.nan
        out[names[m]] = dict(values=[e["point"] if isinstance(e, dict) else np.nan for e in v], lo=[g(e, 0) for e in v], hi=[g(e, 1) for e in v])
    return out
segs = hw.SEGMENTS_18
panels = [("seg_auroc_", "Stenosis ≥70%: AUROC"), ("seg_r_", "Stenosis %: Pearson r"), ("seg_mae_", "Stenosis %: abs. error (points)"),
          ("seg_cto_auprc_", "CTO: AUPRC"), ("seg_thrombus_auprc_", "Thrombus: AUPRC"), ("seg_calcif_auprc_", "Calcification: AUPRC")]
fig, axes = plt.subplots(2, 3, figsize=(hw.WIDTHS["double"] * 1.55, 12.5))
for ax, (p, t), L in zip(axes.flat, panels, "ABCDEF"):
    hw.segment_dots(ax, segs, series([p + g for g in segs]), colors=colors, xlabel=t, legend=False)
    hw.panel_label(ax, L)
hw.shared_legend(fig, colors, y=1.0)
fig.suptitle(f"Per-segment performance, {when}: {SPLIT}, {res["n_studies"]:,} studies / {res['n_patients']:,} patients (95% CI, patient bootstrap)", y=1.03)
hw.stamp(fig, f"DeepCORO-JEPA v21 | {SPLIT} | thrombus/CTO scored only in segments with ≥10 positives; LVP has no % score")
fig.tight_layout(); hw.save(fig, stem + "_segments")
rows = [("T3_ffr", "", "FFR, LAD"), ("T3_ffr", "_prox_lad", "FFR, prox LAD"), ("T3_ffr", "_mid_lad", "FFR, mid LAD"),
        ("T4_ifr", "", "iFR, LAD"), ("T4_ifr", "_prox_lad", "iFR, prox LAD"), ("T4_ifr", "_mid_lad", "iFR, mid LAD")]
fig, axes = plt.subplots(1, 3, figsize=(hw.WIDTHS["double"] * 1.55, 4.6))
for ax, (q, t), L in zip(axes, [("auroc", "Abnormal: AUROC"), ("r", "Value: Pearson r"), ("mae", "Value: abs. error")], "ABC"):
    hw.segment_dots(ax, [r[2] for r in rows], series([f"{r[0]}_{q}{r[1]}" for r in rows]), colors=colors, xlabel=t, legend=False, groups={})
    hw.panel_label(ax, L)
n = res["n_pressure"]; hw.shared_legend(fig, colors, y=1.0)
fig.suptitle(f"FFR and iFR by LAD wire position, {when}: n = {n['FFR']} FFR, {n['iFR']} iFR (95% CI)", y=1.08)
fig.tight_layout(); hw.save(fig, stem + "_pressure"); print("saved", stem)
