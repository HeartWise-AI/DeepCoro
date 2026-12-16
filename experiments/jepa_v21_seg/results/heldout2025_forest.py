"""2025 held-out (descriptive) row: paired difference vs v19.2 for the three locked v21 models. A: headline metrics; B: stenosis AUROC
by segment incl. distal/branch segments (Robert's standing request). Source: results/heldout2025_v21.json."""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/root/.claude/skills/heartwise-figures"); import hw_figures as hw
R = Path(__file__).parent; r = json.load(open(R / "heldout2025_v21.json")); M = r["models"]
ARMS = [("NEW", "v21 new masks", hw.OURS), ("CTL", "v21 old masks (control)", hw.TEAL), ("DESC", "v21 curated only", hw.SLATE)]
A = [("T1_macro_auroc17", "Stenosis AUROC (macro)"), ("T1_micro_auroc17", "Stenosis AUROC (micro)"), ("T2_r17_all", "Stenosis % r"),
     ("T2_r_distal3_imaged", "Distal stenosis r"), ("cto_auroc_macro", "CTO AUROC"), ("cto_auprc_macro", "CTO AUPRC"),
     ("calcif_auroc_macro", "Calcification AUROC"), ("calcif_auprc_macro", "Calcification AUPRC"), ("thrombus_auroc_micro", "Thrombus AUROC (micro)"),
     ("T6_occluded_auroc", "Total occlusion AUROC"), ("T6_occluded_auprc", "Total occlusion AUPRC"), ("T4_ifr_auroc", "iFR <= .89 AUROC (n=35)")]
SEG = ["left_main", "prox_lad", "mid_lad", "dist_lad", "D1", "D2", "prox_lcx", "mid_lcx", "dist_lcx", "om1", "om2", "bx",
       "prox_rca", "mid_rca", "dist_rca", "pda", "posterolateral"]
NAMES = {"left_main": "Left main", "prox_lad": "Prox LAD", "mid_lad": "Mid LAD", "dist_lad": "Distal LAD", "D1": "Diagonal 1", "D2": "Diagonal 2",
         "prox_lcx": "Prox LCx", "mid_lcx": "Mid LCx", "dist_lcx": "Distal LCx", "om1": "Obtuse marginal 1", "om2": "Obtuse marginal 2", "bx": "Ramus",
         "prox_rca": "Prox RCA", "mid_rca": "Mid RCA", "dist_rca": "Distal RCA", "pda": "PDA", "posterolateral": "Posterolateral"}
hw.apply_style(); fig, axes = plt.subplots(1, 2, figsize=(hw.WIDTHS["double"] * 1.4, 5.6))
for ax, rows, lab in ((axes[0], A, "A"), (axes[1], [(f"seg_auroc_{s}", NAMES[s]) for s in SEG], "B")):
    for i, (k, name) in enumerate(rows):
        for j, (m, ml, col) in enumerate(ARMS):
            d = M[m][k]["minus_v19"]; y = i + (j - 1) * .22
            ax.plot([d[1], d[2]], [y, y], color=col, lw=1.4); ax.plot(d[0], y, "o", color=col, ms=4, label=ml if i == 0 else None)
    ax.axvline(0, color="0.4", lw=.8); ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{n}  (v19.2 {M['v19'][k]['point']:.3f})" for k, n in rows], fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("Difference vs v19.2 (paired 95% CI, patient bootstrap)"); hw.panel_label(ax, lab)
axes[0].set_title("Headline metrics", fontsize=9); axes[1].set_title("Stenosis AUROC by segment", fontsize=9)
fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, .975))
fig.suptitle("2025 held-out angiograms (766 studies, 708 patients; descriptive, no selection role): v21 models vs v19.2", y=1.03)
hw.stamp(fig, "DeepCORO-JEPA v21 | 2025 held-out | FFR n=6 not shown | heldout2025_v21.json"); fig.tight_layout(); hw.save(fig, str(R / "hw_heldout2025"))
