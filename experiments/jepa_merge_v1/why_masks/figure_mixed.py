"""Figure: every version of merged model A against production v19.2, full validation."""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
H = Path(__file__).resolve().parent; J = lambda p: json.load(open(p)); m, r, o = J(H / "result_mixed.json"), J(H.parent / "retrain_heads/result_fit.json"), J(H.parent / "mask_head/result_reading.json")
V = [("Old masks", o["A-v19"], "#9aa3ad"), ("New masks", o["N-v19"], "#c8553d"), ("New masks, retrained outputs", r["R-v19"], "#d9a441"), ("New masks for crops only", m["M-v19"], "#2a7f9e")]
P = [("Main measures", [("Stenosis AUROC, 17 seg.", "T1_macro_auroc17"), ("Stenosis % r, 17 seg.", "T2_r17_imaged"), ("Stenosis % r, distal", "T2_r_distal3_imaged"), ("FFR + iFR AUROC", "T3T4_pressure_pooled_auroc"), ("CTO AUPRC", "cto_auprc_micro"), ("Calcification AUPRC", "calcif_auprc_micro"), ("Thrombus AUPRC", "thrombus_auprc_micro"), ("Blocked artery AUPRC*", "T6_occluded_auprc")]),
     ("Distal and branch segments, stenosis AUROC", [(a, "seg_auroc_" + b) for a, b in [("Distal LAD", "dist_lad"), ("Distal LCx", "dist_lcx"), ("Distal RCA", "dist_rca"), ("D1", "D1"), ("D2", "D2"), ("OM1", "om1"), ("OM2", "om2"), ("Ramus", "bx"), ("PDA", "pda"), ("Posterolateral", "posterolateral"), ("LVP", "lvp")]])]
f, ax = plt.subplots(1, 2, figsize=(14, 8.2))
for x, (t, R) in zip(ax, P):
    x.axvline(0, color="#777", lw=1)
    for i, (n, k) in enumerate(R):
        for j, (l, d, c) in enumerate(V):
            if "retrained" in l and (k.startswith("seg_") or k.startswith("T1") or k.startswith("T2") or k.startswith("calcif") or k.startswith("thromb")): continue
            e = d["metrics"][k]; y = i + (j - 1.5) * .19; x.plot(e["ci95"], [y, y], color=c, lw=2); x.plot(e["diff"], y, "o", color=c, ms=6)
    x.set_yticks(range(len(R)), [n for n, _ in R]); x.invert_yaxis(); x.set_title(t, loc="left", fontsize=11); x.set_xlabel("Change from production v19.2 (95% interval); right = better"); [x.spines[s].set_visible(False) for s in ("top", "right", "left")]; x.tick_params(axis="y", length=0); x.grid(axis="x", color="#eee"); x.set_axisbelow(True)
f.suptitle("Merged model A, four versions vs production, 2026-12-29, masks trained on 9,590 images", x=.01, ha="left", fontsize=14, fontweight="bold")
f.text(.01, .925, "Full validation, 4,647 studies. Test set not used. Retrained outputs (7,195 training studies) are shown only for the outputs that were retrained. *Reported only.", fontsize=10, color="#444")
f.legend([plt.Line2D([], [], color=c, marker="o", lw=2) for _, _, c in V], [l for l, _, _ in V], loc="lower center", ncol=4, frameon=False); f.tight_layout(rect=(0, .04, 1, .92)); f.savefig(H / "modelA_four_versions_20261229.png", dpi=150)
