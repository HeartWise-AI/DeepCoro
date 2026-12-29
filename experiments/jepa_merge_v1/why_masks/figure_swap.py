"""Figure: which ingredient of the new masks changes which reading (swap test)."""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = "/volume/DeepCoro/experiments/step3/merge_v1/why_masks/"; a, b = json.load(open(O + "swap_scores.json")), json.load(open(O + "swap_stenosis.json"))
V = [("NNNN", "New masks everywhere", "#5b6470"), ("AANN", "New masks for full views only", "#c8553d"), ("NNAA", "New masks for crops only (mixed)", "#2a7f9e")]
R = [("CTO AUPRC", None), ("Stenosis AUROC, 17 segments", "all17"), ("Distal segments AUROC (3)", "distal"), ("Branch segments AUROC (7)", "branch"), ("Distal LCx AUROC", "auc_dist_lcx"), ("Distal LAD AUROC", "auc_dist_lad"), ("Distal RCA AUROC", "auc_dist_rca"), ("D1 AUROC", "auc_D1"), ("D2 AUROC", "auc_D2"), ("OM1 AUROC", "auc_om1"), ("OM2 AUROC", "auc_om2"), ("PDA AUROC", "auc_pda"), ("Posterolateral AUROC", "auc_posterolateral")]
f, x = plt.subplots(figsize=(10.5, 8)); x.axvline(0, color="#999", lw=1)
for i, (n, k) in enumerate(R):
    for j, (v, l, c) in enumerate(V):
        d, lo, hi = a[v]["cto_minus_old"] if k is None else b[v][k][1:]; y = i + (j - 1) * .24; x.plot([lo, hi], [y, y], color=c, lw=2); x.plot(d, y, "o", color=c, ms=7, label=l if i == 0 else None)
        if i < 4: x.text(.152, y, f"{d:+.3f}", va="center", fontsize=8.5, color="#333")
x.set_yticks(range(len(R)), [n for n, _ in R]); x.invert_yaxis(); x.set_xlim(-.1, .175); x.axhline(.5, color="#ddd", lw=1); x.axhline(3.5, color="#ddd", lw=1); x.set_xlabel("Change from old masks (95% interval); right of 0 = better"); [x.spines[s].set_visible(False) for s in ("top", "right", "left")]; x.tick_params(axis="y", length=0)
f.suptitle("Merged model A, mask swap test, 2026-12-28, masks trained on 9,590 images", x=.02, ha="left", fontsize=13, fontweight="bold"); x.set_title("1,219 validation studies weighted back to 4,647 (430 with a CTO). No retraining, test set not used.", loc="left", fontsize=10, x=-.27); f.legend(*x.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False); f.tight_layout(rect=(0, .04, 1, .97)); f.savefig("modelA_mask_swap_test_20261228.png", dpi=150)
