"""Headline metric card per lineage version (Robert 2026-12-15). Validation, same 4,647 studies for every version.
Writes results/lineage_card.md (table + one line per version for Notion) and results/lineage_card.{png,pdf}."""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/root/.claude/skills/heartwise-figures"); import hw_figures as hw
R = json.load(open("results/lineage_card_val.json")); M = R["models"]
import os
if os.path.exists("results/lineage_card_val_latest.json"):  # later epochs scored separately, same val set and scorer
    M.update({k: v for k, v in json.load(open("results/lineage_card_val_latest.json"))["models"].items() if k != "v19"})
ORDER = [("L_v3", "v3"), ("L_v4", "v4"), ("L_v6", "v6"), ("L_v8", "v8"), ("L_v9", "v9"), ("L_v11", "v11"), ("L_v13", "v13"), ("L_v14", "v14"),
         ("L_v15", "v15"), ("L_v16", "v16"), ("v19", "v19.2"), ("CTL_e1", "v21 control e2"), ("NEW_e1", "v21 new e2")]
ORDER += [(k, n) for k, n in [("CTL_e2", "v21 control final"), ("NEW_e2", "v21 new final"), ("DESC_e1", "v21 no-2025 e2"), ("DESC_e2", "v21 no-2025 final")] if k in M]
CARD = [("T1_macro_auroc17", "Stenosis macro AUROC"), ("T1_micro_auroc17", "Stenosis micro AUROC"), ("T2_r17_imaged", "Stenosis r (17 seg)"),
        ("T2_r_distal3_imaged", "Distal r (LAD/LCx/RCA)"),
        ("cto_auroc_macro", "CTO macro AUROC"), ("cto_auroc_micro", "CTO micro AUROC"), ("thrombus_auroc_macro", "Thrombus macro AUROC"),
        ("thrombus_auroc_micro", "Thrombus micro AUROC"), ("calcif_auroc_macro", "Calcif. macro AUROC"), ("calcif_auroc_micro", "Calcif. micro AUROC"),
        ("T3_ffr_auroc", "FFR AUROC"), ("T3_ffr_r", "FFR r"), ("T4_ifr_auroc", "iFR AUROC"), ("T4_ifr_r", "iFR r")]
# heads that did not exist yet: show "no head" instead of a chance-level number
FIRST = {"cto": "L_v11", "thrombus": "L_v11", "calcif": "L_v11", "T3": "L_v13", "T4": "L_v13"}
keys = [k for k, _ in ORDER]
def has(m, k):
    for pre, first in FIRST.items():
        if k.startswith(pre) and keys.index(m) < keys.index(first): return False
    return True
def v(m, k):
    e = M[m].get(k); return e["point"] if has(m, k) and isinstance(e, dict) and e["point"] == e["point"] else None
L = ["# DeepCORO-JEPA lineage: headline metrics on validation", "",
     f"Same {R['n_studies']:,} studies / {R['n_patients']:,} patients for every version; checkpoint = the epoch that fed the next version. "
     "Stenosis: 17 segments (LVP out), ≥70% (left main ≥50%); r on imaged segments; distal r = mean of distal LAD, LCx, RCA. "
     "Lesions: AUROC macro over segments with ≥10 positives, micro pooled. FFR/iFR: LAD, r on .40–1.00. '–' = head did not exist yet. "
     f"Bootstrap {R['n_bootstrap']} by patient; bold = paired 95% CI vs v19.2 excludes 0.", "",
     "| Version | " + " | ".join(n for _, n in CARD) + " |", "|---|" + "---|" * len(CARD)]
for m, nm in ORDER:
    cells = []
    for k, _ in CARD:
        x = v(m, k)
        if x is None: cells.append("–"); continue
        d = M[m][k].get("minus_v19"); s = f"{x:.3f}"
        cells.append(f"**{s}**" if d and (d[1] > 0 or d[2] < 0) else s)
    L.append(f"| {nm} | " + " | ".join(cells) + " |")
L += ["", "## One line per version (for Notion rows)", ""]
def f(m, k): x = v(m, k); return "–" if x is None else f"{x:.3f}"
for m, nm in ORDER:
    L.append(f"- {nm}: stenosis AUROC {f(m,'T1_macro_auroc17')} macro / {f(m,'T1_micro_auroc17')} micro, r {f(m,'T2_r17_imaged')}, distal r {f(m,'T2_r_distal3_imaged')}; "
             f"CTO {f(m,'cto_auroc_macro')}/{f(m,'cto_auroc_micro')}, thrombus {f(m,'thrombus_auroc_macro')}/{f(m,'thrombus_auroc_micro')}, "
             f"calcification {f(m,'calcif_auroc_macro')}/{f(m,'calcif_auroc_micro')} (AUROC macro/micro); "
             f"FFR AUROC {f(m,'T3_ffr_auroc')} r {f(m,'T3_ffr_r')}, iFR AUROC {f(m,'T4_ifr_auroc')} r {f(m,'T4_ifr_r')}")
open("results/lineage_card.md", "w").write("\n".join(L) + "\n")
hw.apply_style()
groups = [("Stenosis", CARD[0:4]), ("CTO / thrombus / calcification (AUROC)", CARD[4:10]), ("FFR / iFR (LAD)", CARD[10:14])]
fig, axes = plt.subplots(1, 3, figsize=(hw.WIDTHS["double"] * 1.7, 6.0))
x = np.arange(len(ORDER)); cols = hw.SERIES + ["#8C564B", "#7F7F7F"]
for ax, (t, items), Lt in zip(axes, groups, "ABC"):
    for i, (k, nm) in enumerate(items):
        y = [v(m, k) for m, _ in ORDER]; y = [np.nan if q is None else q for q in y]
        ax.plot(x, y, "o-", color=cols[i], lw=1.4, ms=4, label=nm)
    ax.axvline(keys.index("v19"), color="#4E79A7", lw=0.8, ls=":")
    ax.set_xticks(x, [nm for _, nm in ORDER], rotation=60, ha="right"); ax.set_title(t); ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, frameon=False); hw.panel_label(ax, Lt)
fig.suptitle(f"DeepCORO-JEPA lineage, validation ({R['n_studies']:,} studies): headline metrics per version (dotted line = v19.2 production)", y=1.02)
hw.stamp(fig, "points only; CIs in results/lineage_card_val.json | '–'/gaps = head not present yet")
fig.tight_layout(); hw.save(fig, "results/lineage_card"); print("saved")
