"""v22 per-epoch log (prereg_v22 amendment A4): every scored epoch (results/epoch_scores/V22_eN.json, score_v21.py vs v19.2, 500
patient bootstraps) -> results/v22_epochs.md (table: headline metrics, paired difference vs v19.2, gate, selection score) and
results/v22_epochs.{png,pdf} (HeartWise style: one panel per target family, v19.2 as a dotted line). Section 3 is only applied
for real after the run; the 'score' column here is the same formula, shown for monitoring, and epochs 1-3 are not candidates.
Usage: python v22_curve.py"""
import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/root/.claude/skills/heartwise-figures"); import hw_figures as hw

R = Path(__file__).parent / "results"; files = sorted((R / "epoch_scores").glob("V22_e*.json"), key=lambda f: int(f.stem.split("_e")[1]))
GATE = ["T1_macro_auroc17", "T6_occluded_auroc", "T6_occluded_auprc", "thrombus_auprc_macro", "thrombus_auprc_micro"]
ITEMS = {"stenosis r": ["T2_r17_imaged"], "FFR AUROC": ["T3_ffr_auroc"], "FFR r": ["T3_ffr_r"], "iFR AUROC": ["T4_ifr_auroc"],
         "iFR r": ["T4_ifr_r"], "CTO AUPRC": ["cto_auprc_macro", "cto_auprc_micro"], "calcif. AUPRC": ["calcif_auprc_macro", "calcif_auprc_micro"]}
COLS = [("T1_macro_auroc17", "Sten. AUROC"), ("T1_micro_auroc17", "Sten. micro"), ("T2_r17_imaged", "Sten. r"), ("T2_r_distal3_imaged", "Distal r"),
        ("cto_auroc_macro", "CTO AUROC"), ("thrombus_auroc_macro", "Thromb. AUROC"), ("calcif_auroc_macro", "Calcif. AUROC"),
        ("T6_occluded_auroc", "Occl. AUROC"), ("T3_ffr_auroc", "FFR AUROC"), ("T3_ffr_r", "FFR r"), ("T4_ifr_auroc", "iFR AUROC"), ("T4_ifr_r", "iFR r")]
rows, ref = [], None
for f in files:
    r = json.load(open(f)); M = r["models"]; ref = M["v19"]; k = [m for m in M if m != "v19"][0]; e = M[k]
    gate = all(e[g]["ci"][1] >= ref[g]["ci"][0] for g in GATE)
    z = {n: float(np.mean([e[c]["minus_v19"][0] / e[c]["sd_minus_v19"] for c in cs])) for n, cs in ITEMS.items()}
    rows.append({"epoch": int(k.split("_e")[1]) + 1, "e": e, "gate": gate, "score": float(np.mean(list(z.values()))), "z": z})
L = ["# v22 per-epoch validation log (4,647 studies / 4,052 patients; vs v19.2, paired patient bootstrap, 500 draws)", "",
     "| Epoch | " + " | ".join(c[1] for c in COLS) + " | Gate | Score (z) |", "|" + "---|" * (len(COLS) + 3)]
L.append("| v19.2 | " + " | ".join(f"{ref[c]['point']:.3f}" for c, _ in COLS) + " | | |") if ref else None
for r in rows:
    cell = lambda c: f"{r['e'][c]['point']:.3f} ({r['e'][c]['minus_v19'][0]:+.3f}{'*' if r['e'][c]['minus_v19'][1] > 0 or r['e'][c]['minus_v19'][2] < 0 else ''})"
    L.append(f"| {r['epoch']}{'' if r['epoch'] > 3 else ' (not a candidate)'} | " + " | ".join(cell(c) for c, _ in COLS) +
             f" | {'pass' if r['gate'] else 'FAIL'} | {r['score']:+.2f} |")
L += ["", "(difference vs v19.2; * = paired 95% CI excludes 0). Score = prereg section 3 formula (mean z of 7 items), monitoring only."]
(R / "v22_epochs.md").write_text("\n".join(L) + "\n")
if rows:
    hw.apply_style(); x = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(hw.WIDTHS["double"] * 1.5, 3.6))
    panels = [("Stenosis", COLS[:4]), ("CTO / thrombus / calcification / occlusion (AUROC)", COLS[4:8]), ("FFR / iFR (LAD)", COLS[8:])]
    for ax, (t, cs), L_ in zip(axes, panels, "ABC"):
        for (c, lab), col in zip(cs, hw.SERIES):
            ax.plot(x, [r["e"][c]["point"] for r in rows], "o-", color=col, lw=1.6, ms=4, label=lab)
            ax.axhline(ref[c]["point"], color=col, ls=":", lw=1)
        ax.set_title(t, fontsize=9); ax.set_xlabel("Epoch"); ax.set_xticks(range(1, 11)); ax.set_xlim(.5, 10.5); hw.panel_label(ax, L_)
        ax.legend(fontsize=6.5, loc="lower right", frameon=False)
    fig.suptitle("v22 (restart from EchoJEPA, new masks): validation after each epoch; dotted = v19.2", y=1.03)
    hw.stamp(fig, "DeepCORO-JEPA v22 | validation 4,647 studies | points only; CIs in results/epoch_scores"); fig.tight_layout()
    hw.save(fig, str(R / "v22_epochs"))
print("\n".join(L))
# all models, every epoch, side by side (Robert 2026-12-16): results/epochs_all_models.{md,png,pdf}, mirrored to Notion
import subprocess; subprocess.run([sys.executable, str(Path(__file__).parent / "epochs_all.py")], check=False, stdout=subprocess.DEVNULL)
subprocess.run([sys.executable, str(Path(__file__).parent / "scaling_curve.py")], check=False, stdout=subprocess.DEVNULL)  # scaling view (Robert 2026-12-17)
subprocess.run([sys.executable, str(Path(__file__).parent / "v23_curve.py")], check=False, stdout=subprocess.DEVNULL)  # v23 table/figure
