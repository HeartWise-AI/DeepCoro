"""Release-rule forest (prereg_v21 section 4): paired difference vs v19.2 (95% CI, patient bootstrap) on the held-out test for
the 7 score metrics (A) and the no-loss gate + T1 (B), for the three locked v21 models. Higher is better for every row shown.
Usage: release_forest.py test_read_v21.json OUT_STEM"""
import json, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/root/.claude/skills/heartwise-figures"); import hw_figures as hw

R = json.load(open(sys.argv[1])); M = R["models"]
MOD = [("NEW_lock", "New masks, locked (epoch 1)", hw.OURS), ("CTL_lock", "Control, locked (epoch 2)", hw.TEAL),
       ("DESC_lock", "Without 2025, locked (final; descriptive)", hw.SLATE)]
A = [("T2_r17_imaged", "Stenosis % r (imaged)"), ("T3_ffr_auroc", "FFR AUROC"), ("T3_ffr_r", "FFR r"), ("T4_ifr_auroc", "iFR AUROC"),
     ("T4_ifr_r", "iFR r"), ("cto_auprc_macro", "CTO AUPRC macro"), ("cto_auprc_micro", "CTO AUPRC micro"),
     ("calcif_auprc_macro", "Calcif. AUPRC macro"), ("calcif_auprc_micro", "Calcif. AUPRC micro")]
B = [("T1_macro_auroc18", "Stenosis AUROC, 18 seg (bound -.01)"), ("T1_macro_auroc17", "Stenosis AUROC, 17 seg"),
     ("T6_occluded_auroc", "Occluded AUROC"), ("T6_occluded_auprc", "Occluded AUPRC"),
     ("thrombus_auprc_macro", "Thrombus AUPRC macro"), ("thrombus_auprc_micro", "Thrombus AUPRC micro")]
hw.apply_style()
fig, axes = plt.subplots(1, 2, figsize=(hw.WIDTHS["double"] * 1.6, 6.2))
for ax, rows, L, title in ((axes[0], A, "A", "Score metrics: release needs one CI > 0"), (axes[1], B, "B", "Stenosis bound (-.01, row 1) and no-loss gate (CI overlap)")):
    for i, (k, lab) in enumerate(rows):
        for j, (m, _, c) in enumerate(MOD):
            d = M[m][k]["minus_v19"]; y = i + (j - 1) * .25
            ax.plot([d[1], d[2]], [y, y], color=c, lw=1.6); ax.plot(d[0], y, "o", color=c, ms=5, mec="white", mew=.6)
    ax.axvline(0, color=hw.CHANCE, ls=":", lw=1)
    if L == "B": ax.plot([-.01, -.01], [-.45, .45], color=hw.DELTA, ls="--", lw=.9); ax.text(-.0098, -.5, "-.01 bound", color=hw.DELTA, fontsize=7)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows]); ax.invert_yaxis()
    ax.set_xlabel("Difference vs v19.2 (95% CI)"); ax.set_title(title, fontsize=10); hw.panel_label(ax, L)
fig.legend(handles=[plt.Line2D([], [], color=c, marker="o", lw=1.6, label=l) for _, l, c in MOD], loc="upper center", ncol=3,
           bbox_to_anchor=(.5, 1.0), frameon=False)
fig.suptitle(f"v21 release rule on the held-out test (read once): {R['n_studies']:,} studies / {R['n_patients']:,} patients; "
             f"FFR n = {R['n_pressure']['FFR']}, iFR n = {R['n_pressure']['iFR']}", y=1.05)
hw.stamp(fig, "DeepCORO-JEPA v21 | held-out test | paired patient bootstrap, 2,000 draws | none of the 3 models meets the rule")
fig.tight_layout(); hw.save(fig, sys.argv[2]); print("saved")
