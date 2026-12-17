"""Every scored epoch of every DeepCORO-JEPA model on the same validation set (4,647 studies, score_v21.py), side by side.
Robert, 2026-12-16: "save these epochs to Notion always for each model ... and compare against v21 epochs".
Inputs: v21 arms NEW/CTL (jepa_v21_seg/results/val_selection_all_epochs.json), DESC (val_selection_desc_epochs.json),
v22 (results/epoch_scores/V22_eN.json). Outputs: results/epochs_all_models.md (the table mirrored to Notion) and
results/epochs_all_models.{png,pdf} (one panel per target, v22 vs the v21 arms, v19.2 dotted). Called by v22_curve.py.
Usage: python epochs_all.py"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/root/.claude/skills/heartwise-figures"); import hw_figures as hw

H = Path(__file__).parent; R = H / "results"; V21 = H.parent / "jepa_v21_seg" / "results"
pt = lambda v: v["point"] if isinstance(v, dict) else v
models = {}  # name -> {epoch(1-based): metrics}
for f in ["val_selection_all_epochs.json", "val_selection_desc_epochs.json"]:
    M = json.load(open(V21 / f)); M = M.get("models", M)
    for k, v in M.items():
        if k == "v19": ref = v; continue
        arm, e = k.split("_e"); models.setdefault(f"v21 {arm}", {})[int(e) + 1] = v
for tag in ("V22", "V23"):  # v23 = v22 epoch 4 continued (prereg_v23 amendment B1); its epochs are numbered 1-9 within v23
    for f in sorted((R / "epoch_scores").glob(f"{tag}_e*.json")):
        M = json.load(open(f))["models"]; k = [m for m in M if m != "v19"][0]
        models.setdefault(tag.lower(), {})[int(k.split("_e")[1]) + 1] = M[k]
HEAD = [("T1_macro_auroc17", "Sten. AUROC"), ("T2_r17_imaged", "Sten. % r"), ("T2_r_distal3_imaged", "Distal r"),
        ("cto_auroc_macro", "CTO AUROC"), ("calcif_auroc_macro", "Calcif. AUROC"), ("thrombus_auroc_macro", "Thromb. AUROC"),
        ("T6_occluded_auroc", "Occl. AUROC"), ("T3_ffr_auroc", "FFR AUROC"), ("T3_ffr_r", "FFR r"), ("T4_ifr_auroc", "iFR AUROC"), ("T4_ifr_r", "iFR r")]
SEGS = [("dist_lad", "dist LAD"), ("dist_lcx", "dist LCx"), ("dist_rca", "dist RCA"), ("D1", "D1"), ("D2", "D2"), ("om1", "OM1"),
        ("om2", "OM2"), ("pda", "PDA"), ("posterolateral", "PL"), ("lvp", "LVP")]
order = ["v21 NEW", "v21 CTL", "v21 DESC", "v22", "v23"]

def table(cols):
    L = ["| Model | Epoch | " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * (len(cols) + 2),
         "| v19.2 (production) | - | " + " | ".join(f"{pt(ref[c]):.3f}" for c, _ in cols) + " |"]
    for m in order:
        for e, v in sorted(models.get(m, {}).items()):
            L.append(f"| {m} | {e} | " + " | ".join(f"{pt(v[c]):.3f} ({pt(v[c]) - pt(ref[c]):+.3f})" for c, _ in cols) + " |")
    return L

L = ["# DeepCORO-JEPA: validation after every epoch, all models (4,647 studies / 4,052 patients; same scorer)", "",
     "Value (difference vs v19.2). v21 arms started from v19.2 itself (same encoder and heads, distillation to v19.2); "
     "v22 starts from the EchoJEPA encoder with all-new heads and no distillation, so its early epochs start lower.", "",
     "## Targets", ""] + table(HEAD) + ["", "## Distal and branch segments (stenosis AUROC)", ""] + \
    table([(f"seg_auroc_{s}", n) for s, n in SEGS]) + \
    ["", "v21 per-epoch intervals: jepa_v21_seg/results/val_selection_*.json; v22: jepa_v22_rebuild/results/epoch_scores/ "
     "(paired patient bootstrap, 500 draws). v22 epochs 1-3 are not selection candidates (prereg_v22 section 3)."]
(R / "epochs_all_models.md").write_text("\n".join(L) + "\n")

hw.apply_style()
P = [("T1_macro_auroc17", "Stenosis AUROC"), ("T2_r17_imaged", "Stenosis % correlation"), ("T2_r_distal3_imaged", "Distal segments correlation"),
     ("cto_auroc_macro", "CTO AUROC"), ("calcif_auroc_macro", "Calcification AUROC"), ("thrombus_auroc_macro", "Thrombus AUROC"),
     ("T3_ffr_auroc", "FFR AUROC (LAD)"), ("T4_ifr_auroc", "iFR AUROC (LAD)")]
col = {"v23": "#7a1f2b", "v22": hw.OURS, "v21 NEW": hw.TEAL, "v21 CTL": hw.SLATE, "v21 DESC": "#9aa5b1"}
fig, axes = plt.subplots(2, 4, figsize=(hw.WIDTHS["double"] * 1.5, 5.4))
for i, (ax, (c, t)) in enumerate(zip(axes.flat, P)):
    for m in order:
        d = models.get(m, {})
        if d:
            x = sorted(d); ax.plot(x, [pt(d[e][c]) for e in x], "o-", color=col[m], lw=2 if m == "v22" else 1.2, ms=4 if m == "v22" else 3, label=m)
    ax.axhline(pt(ref[c]), color="k", ls=":", lw=1, label="v19.2")
    ax.set_title(t, fontsize=8.5); ax.set_xticks(range(1, 11)); ax.set_xlim(.5, 10.5); hw.panel_label(ax, "ABCDEFGH"[i])
    if i >= 4: ax.set_xlabel("Epoch")
h, l = axes.flat[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(.5, 1.0))
fig.suptitle("Validation after every epoch: v22 vs the v21 arms (dotted = production v19.2)", y=1.05)
hw.stamp(fig, "DeepCORO-JEPA | validation 4,647 studies | same scorer for all models"); fig.tight_layout()
hw.save(fig, str(R / "epochs_all_models"))
print("\n".join(L))
