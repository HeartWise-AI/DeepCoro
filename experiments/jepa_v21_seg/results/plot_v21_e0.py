"""v21 figure: paired change vs v19.2 (95% CI, patient bootstrap), full validation. Series: screen S2 and each scored epoch."""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
names = [("T1_macro_auroc17", "Stenosis ≥70% (AUROC)"), ("T2_r17_imaged", "Stenosis % (r)"),
         ("T3_ffr_auroc", "FFR abnormal (AUROC)"), ("T3_ffr_r", "FFR value (r)"), ("T4_ifr_auroc", "iFR abnormal (AUROC)"), ("T4_ifr_r", "iFR value (r)"),
         ("cto_auprc_macro", "CTO (AUPRC)"), ("calcif_auprc_macro", "Calcification (AUPRC)"), ("thrombus_auprc_macro", "Thrombus (AUPRC)"),
         ("T6_occluded_auroc", "Total occlusion (AUROC)"), ("T6_occluded_auprc", "Total occlusion (AUPRC)")]
series = [("results/val_e0.json", "CTL_e0", BLUE, "Control: retrained with old masks, epoch 1 of 3"),
          ("results/val_e0.json", "NEW_e0", ORANGE, "New model: retrained with new masks + crop fix, epoch 1 of 3")]
fig, a = plt.subplots(figsize=(9, 6.2))
for si, (f, key, col, lab) in enumerate(series):
    m = json.load(open(f))["models"][key]; off = 0.17 - 0.34 * si
    for i, (k, _) in enumerate(names):
        d, lo, hi = m[k]["minus_v19"]; y = len(names) - 1 - i + off
        a.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round")
        a.plot(d, y, "o", color=col, ms=7, mec="white", mew=1.5, label=lab if i == 0 else None)
        a.text(0.168, y, f"{d:+.3f}", va="center", ha="right", color=INK, fontsize=8.5)
a.set_yticks(range(len(names))); a.set_yticklabels([n for _, n in names][::-1])
a.axvline(0, color=INK, lw=1); a.set_xlim(-0.13, 0.17); a.grid(axis="x", color=GRID); a.set_axisbelow(True)
a.set_xlabel("Change vs v19.2 (paired, 95% CI, patient bootstrap)")
a.set_title("v21 so far: full validation, 4,647 studies / 4,052 patients\nAfter epoch 1 of 3 (not for selection: rule reads all 3 epochs)", loc="left", color=INK, fontsize=11)
a.legend(frameon=False, loc="lower left", fontsize=9, bbox_to_anchor=(0, -0.22), ncol=1)
for s in ("top", "right"): a.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("results/v21_status_e0.png", dpi=160); print("saved")
