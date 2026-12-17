"""Scaling view (Robert, 2026-12-17): validation metrics against training exposure (study visits, log scale) for the v3 -> v19.2
lineage, the v21 arms and v22, all scored on the same 4,647 validation studies by score_v21.py.
x = cumulative study visits up to the checkpoint that was scored. Lineage: summed along the warm-start chain from v3 (parents from
each run_config.json; v3 6k, v4 6k, v6 6k, v8 7.5k, v9 7.5k, v11 15k, v13 7.5k, v14 12k, v15 8k, v16 12k, v19.2 12k). Training
before v3 (Runs 9-24 and the joint multilayer run) is NOT counted, so lineage points sit further right in reality. v22 counts from
the EchoJEPA ft ep15 encoder (its decoder pretraining on ARCADE not counted). Outputs results/scaling_curve.{png,pdf,md}.
Usage: python scaling_curve.py"""
import json, sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/root/.claude/skills/heartwise-figures"); import hw_figures as hw

H = Path(__file__).parent; R = H / "results"; V21 = H.parent / "jepa_v21_seg" / "results"
pt = lambda v: v["point"] if isinstance(v, dict) else v
L = json.load(open(V21 / "lineage_card_val.json"))["models"]
chain = [("v3", "L_v3", 6000), ("v4", "L_v4", 6000), ("v6", "L_v6", 6000), ("v8", "L_v8", 7500), ("v9", "L_v9", 7500),
         ("v11", "L_v11", 15000), ("v13", "L_v13", 7500), ("v14", "L_v14", 12000), ("v15", "L_v15", 8000), ("v16", "L_v16", 12000),
         ("v19.2", "v19", 12000)]
lin, x = [], 0
for name, key, n in chain:
    x += n; lin.append((name, x, L[key]))
X19 = x
v21 = {}
for f in ["val_selection_all_epochs.json", "val_selection_desc_epochs.json"]:
    M = json.load(open(V21 / f)); M = M.get("models", M)
    for k, v in M.items():
        if k != "v19": arm, e = k.split("_e"); v21.setdefault(arm, []).append((X19 + 4000 * (int(e) + 1), v))
v22 = []
for f in sorted((R / "epoch_scores").glob("V22_e*.json"), key=lambda f: int(f.stem.split("_e")[1])):
    M = json.load(open(f))["models"]; k = [m for m in M if m != "v19"][0]; v22.append((4000 * (int(k.split("_e")[1]) + 1), M[k]))
v23 = []  # v23 starts from v22 epoch 4 (16,000 visits) and adds 13,000 visits per epoch
for f in sorted((R / "epoch_scores").glob("V23_e*.json"), key=lambda f: int(f.stem.split("_e")[1])):
    M = json.load(open(f))["models"]; k = [m for m in M if m != "v19"][0]; v23.append((16000 + 13000 * (int(k.split("_e")[1]) + 1), M[k]))

def get(m, key):
    if key == "distal_auroc":
        vals = [pt(m[f"seg_auroc_{s}"]) for s in ("dist_lad", "dist_lcx", "dist_rca") if f"seg_auroc_{s}" in m]
        return float(np.mean(vals)) if len(vals) == 3 else np.nan
    v = m.get(key); v = pt(v) if v is not None else np.nan
    return np.nan if v is None else float(v)

P = [("T1_macro_auroc17", "Stenosis macro AUROC"), ("T2_mae17_imaged", "Stenosis % MAE (lower is better)"),
     ("T2_r17_imaged", "Stenosis % Pearson r"), ("distal_auroc", "Distal LAD/LCx/RCA AUROC (mean)"),
     ("T2_r_distal3_imaged", "Distal LAD/LCx/RCA Pearson r"), ("cto_auroc_macro", "CTO macro AUROC"),
     ("thrombus_auroc_macro", "Thrombus macro AUROC"), ("calcif_auroc_macro", "Calcification macro AUROC")]
# DeepCORO-CLIP (published model, deployed checkpoint) on the curated test set, HANDOFF 2026-11-15 v15 TEST table:
# stenosis macro AUROC 17 seg .846, mean r 17 seg .333. Test-set values, drawn as reference lines only (v19.2 on the same test: .879 18-seg, r .543).
CLIP = {"T1_macro_auroc17": .846, "T2_r17_imaged": .333}
hw.apply_style()
fig, axes = plt.subplots(2, 4, figsize=(hw.WIDTHS["double"] * 1.6, 6.0))
for i, (ax, (k, t)) in enumerate(zip(axes.flat, P)):
    xs = [a for _, a, _ in lin]; ys = [get(m, k) for _, _, m in lin]
    ax.plot(xs, ys, "o-", color=hw.SLATE, lw=1.3, ms=3.5, label="v3 → v19.2 lineage (warm-start chain)")
    for (n, a, _), y in zip(lin, ys):
        if n in ("v3", "v9", "v19.2") and np.isfinite(y):
            ax.annotate(n, (a, y), textcoords="offset points", xytext=(0, -11 if n == "v19.2" else 5), ha="center", fontsize=6, color=hw.SLATE)
    for arm, pts in v21.items():
        pts = sorted(pts); ax.plot([p[0] for p in pts], [get(m, k) for _, m in pts], "s-", color=hw.TEAL, lw=.8, ms=2.5, alpha=.7,
                                   label="v21 arms (from v19.2)" if arm == "NEW" else None)
    if v22:
        ax.plot([p[0] for p in v22], [get(m, k) for _, m in v22], "o-", color=hw.OURS, lw=2, ms=4.5, label="v22 (restart from EchoJEPA)")
    if v23:
        ax.plot([16000] + [p[0] for p in v23], [get(v22[3][1], k) if len(v22) > 3 else np.nan] + [get(m, k) for _, m in v23], "D-",
                color="#7a1f2b", lw=2, ms=4, label="v23 (v22 epoch 4 continued, full passes)")
    ax.axhline(get(L["v19"], k), color="k", ls=":", lw=.9, label="v19.2 (production)")
    if k in CLIP:  # DeepCORO-CLIP deployed checkpoint, scored on OUR TEST set (3,194 studies); it has no read on this validation set
        ax.axhline(CLIP[k], color="#8a8a8a", ls="--", lw=1, label="DeepCORO-CLIP (test set, 3,194 studies)")
    ax.set_xscale("log"); ax.set_xlim(3000, 300000); ax.set_title(t, fontsize=8.5); hw.panel_label(ax, "ABCDEFGH"[i])
    if i >= 4: ax.set_xlabel("Training study visits (log scale)")
h, l = axes.flat[0].get_legend_handles_labels()  # panel A carries every series incl. CLIP
fig.legend(h, l, loc="upper center", ncol=5, frameon=False, fontsize=8, bbox_to_anchor=(.5, 1.0))
fig.suptitle("Validation metrics vs training exposure (same 4,647 validation studies)", y=1.05)
hw.stamp(fig, "Lineage x counts visits from v3 on only (pre-v3 Runs 9-24 not counted); lesion heads start at v11. 4,000 visits = 1 v22 epoch")
fig.tight_layout(); hw.save(fig, str(R / "scaling_curve"))
rows = ["| Model | Visits | " + " | ".join(t for _, t in P) + " |", "|" + "---|" * (len(P) + 2)]
for n, a, m in lin: rows.append(f"| {n} | {a:,} | " + " | ".join(f"{get(m, k):.3f}" for k, _ in P) + " |")
for a, m in v22: rows.append(f"| v22 e{a // 4000} | {a:,} | " + " | ".join(f"{get(m, k):.3f}" for k, _ in P) + " |")
for a, m in v23: rows.append(f"| v23 e{(a - 16000) // 13000} | {a:,} | " + " | ".join(f"{get(m, k):.3f}" for k, _ in P) + " |")
(R / "scaling_curve.md").write_text("\n".join(rows) + "\n"); print("\n".join(rows))
