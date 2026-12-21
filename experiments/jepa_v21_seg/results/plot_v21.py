"""v21 result figure: paired change vs v19.2 with 95% CI. Left: screen S2 (validation, all targets). Right: interim epoch-0 (partial validation)."""
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK})
s2 = json.load(open("results/screen_s2_val.json"))["models"]["s2_v19+v4masks"]
names = [("T1_macro_auroc18", "Stenosis ≥70% (AUROC)"), ("T2_r17_imaged", "Stenosis % (r)"), ("T2_icc17_imaged", "Stenosis % (ICC)"),
         ("T3_ffr_auroc", "FFR abnormal (AUROC)"), ("T3_ffr_r", "FFR value (r)"), ("T4_ifr_auroc", "iFR abnormal (AUROC)"), ("T4_ifr_r", "iFR value (r)"),
         ("cto_auprc_macro", "CTO (AUPRC)"), ("calcif_auprc_macro", "Calcification (AUPRC)"), ("thrombus_auprc_macro", "Thrombus (AUPRC)"),
         ("T6_occluded_auroc", "Total occlusion (AUROC)"), ("T6_occluded_auprc", "Total occlusion (AUPRC)")]
pr = json.load(open("results/prelim_partial_val.json"))
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1.35, 1]})
for i, (k, lab) in enumerate(names):
    d, lo, hi = s2[k]["minus_v19"]; y = len(names) - 1 - i
    a.plot([lo, hi], [y, y], color=BLUE, lw=2, solid_capstyle="round"); a.plot(d, y, "o", color=BLUE, ms=8, mec="white", mew=2)
    a.text(0.105, y, f"{d:+.3f}", va="center", ha="right", color=INK, fontsize=9)
a.set_yticks(range(len(names))); a.set_yticklabels([n for _, n in names][::-1])
a.axvline(0, color=INK, lw=1); a.set_xlim(-0.1, 0.11); a.set_xticks([-0.1,-0.05,0,0.05,0.1]); a.grid(axis="x", color=GRID); a.set_axisbelow(True)
a.set_xlabel("Change vs v19.2 (paired, 95% CI)"); a.set_title("Screen S2: v19.2 + new masks, no training\nfull validation, 4,647 studies", loc="left", color=INK, fontsize=11)
for s in ("top", "right"): a.spines[s].set_visible(False)
key = "all three (studies the new model has finished)"; blk = pr[key]
rows = [("auroc", "Stenosis ≥70% (mean AUROC)"), ("r", "Stenosis % (mean r)")]
for j, (m, lab) in enumerate(rows):
    for off, arm, col, nm in [(0.12, "CTL e0", BLUE, "Control (old masks)"), (-0.12, "NEW e0", ORANGE, "New model (new masks)")]:
        d, lo, hi = blk[arm][m]; y = 1 - j + off
        b.plot([lo, hi], [y, y], color=col, lw=2, solid_capstyle="round"); b.plot(d, y, "o", color=col, ms=8, mec="white", mew=2, label=nm if j == 0 else None)
        b.text(0.0135, y, f"{d:+.3f}", va="center", ha="right", color=INK, fontsize=9)
b.set_yticks([1, 0]); b.set_yticklabels([r[1] for r in rows]); b.set_ylim(-0.6, 1.6)
b.axvline(0, color=INK, lw=1); b.set_xlim(-0.025, 0.014); b.set_xticks([-0.02,-0.01,0,0.01]); b.grid(axis="x", color=GRID); b.set_axisbelow(True)
b.set_xlabel("Change vs v19.2 (95% CI, study bootstrap)")
b.set_title(f"Interim, after epoch 1 of 3\n{blk['n']:,} validation studies so far (not for selection)", loc="left", color=INK, fontsize=11)
b.legend(frameon=False, loc="lower left", fontsize=9)
for s in ("top", "right"): b.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig("results/v21_status.png", dpi=160); print("saved")
