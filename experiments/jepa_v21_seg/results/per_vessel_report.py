"""Per-vessel absolute values (Robert 2026-12-15): stenosis AUROC, r, MAE; CTO, thrombus, calcification AUPRC; FFR/iFR by LAD position.
Usage: per_vessel_report.py RESULT_JSON OUT_STEM TITLE MODEL:label ...  -> OUT_STEM.md and OUT_STEM.png"""
import json, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
GRAY, BLUE, ORANGE, INK, MUTED, GRID = "#9a9a9a", "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
SEG = [("left_main", "Left main"), ("prox_lad", "Proximal LAD"), ("mid_lad", "Mid LAD"), ("dist_lad", "Distal LAD"), ("D1", "First diagonal"), ("D2", "Second diagonal"),
       ("prox_lcx", "Proximal LCx"), ("mid_lcx", "Mid LCx"), ("dist_lcx", "Distal LCx"), ("om1", "First marginal"), ("om2", "Second marginal"), ("bx", "Ramus"),
       ("prox_rca", "Proximal RCA"), ("mid_rca", "Mid RCA"), ("dist_rca", "Distal RCA"), ("pda", "PDA"), ("posterolateral", "Posterolateral (RCA)"), ("lvp", "LVP")]
MET = [("seg_auroc_", "Stenosis ≥70% AUROC", "{:.3f}"), ("seg_r_", "Stenosis % r", "{:.3f}"), ("seg_mae_", "Stenosis % abs. error (pts)", "{:.1f}"),
       ("seg_cto_auprc_", "CTO AUPRC", "{:.3f}"), ("seg_thrombus_auprc_", "Thrombus AUPRC", "{:.3f}"), ("seg_calcif_auprc_", "Calcification AUPRC", "{:.3f}")]
res, stem, title = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
models = [("v19", "v19.2")] + [tuple(m.split(":", 1)) for m in sys.argv[4:]]; cols = [GRAY, BLUE, ORANGE]
R = res["models"]
def val(m, k):
    v = R[m].get(k); return v["point"] if isinstance(v, dict) and v["point"] == v["point"] else None
def cell(m, k, f):
    v = R[m].get(k)
    if not isinstance(v, dict) or v["point"] != v["point"]: return "–"
    s = f.format(v["point"]); d = v.get("minus_v19")
    if d and (d[1] > 0 or d[2] < 0): s = f"**{s}**"  # paired CI vs v19.2 excludes 0
    return s
L = [f"# {title}", "", f"Validation, {res['n_studies']:,} studies / {res['n_patients']:,} patients. Bold = paired 95% CI vs v19.2 excludes 0. "
     "– = fewer than 10 positives in validation (not scored) or not applicable (LVP has no % score).", "",
     "Columns per metric: " + " / ".join(l for _, l in models), "",
     "| Segment | " + " | ".join(l for _, l, _ in MET) + " |", "|---|" + "---|" * len(MET)]
for g, n in SEG:
    L.append(f"| {n} | " + " | ".join(" / ".join(cell(m, p + g, f) for m, _ in models) for p, _, f in MET) + " |")
L += ["", "## FFR and iFR by wire position (LAD only; no other vessel has pressure labels)", "",
      "| Measure | " + " | ".join(l for _, l in models) + " |", "|---|" + "---|" * len(models)]
for t, nm in (("T3_ffr", "FFR"), ("T4_ifr", "iFR")):
    for pos, pn in (("", "LAD, all"), ("_prox_lad", "proximal LAD"), ("_mid_lad", "mid LAD")):
        for q, qn, f in (("auroc", "AUROC", "{:.3f}"), ("r", "r", "{:.3f}"), ("mae", "abs. error", "{:.3f}")):
            L.append(f"| {nm} {pn}: {qn} | " + " | ".join(cell(m, f"{t}_{q}{pos}", f) for m, _ in models) + " |")
open(stem + ".md", "w").write("\n".join(L) + "\n")
fig, axes = plt.subplots(1, 6, figsize=(19, 7.5), sharey=True)
for ax, (p, lab, f) in zip(axes, MET):
    for si, (m, ml) in enumerate(models):
        for i, (g, _) in enumerate(SEG):
            v = val(m, p + g); y = len(SEG) - 1 - i + 0.22 - 0.22 * si
            if v is not None: ax.plot(v, y, "o", color=cols[si], ms=6, mec="white", mew=1, label=ml if i == 0 or (ax.get_legend_handles_labels()[1].count(ml) == 0) else None)
    ax.set_title(lab, fontsize=10, color=INK, loc="left"); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for i in range(len(SEG)):
        if i % 2 == 0: ax.axhspan(i - 0.5, i + 0.5, color="#f6f6f6", zorder=0)
axes[0].set_yticks(range(len(SEG))); axes[0].set_yticklabels([n for _, n in SEG][::-1]); axes[0].set_ylim(-0.6, len(SEG) - 0.4)
h, l = axes[0].get_legend_handles_labels(); seen = {}
for hh, ll in zip(h, l): seen.setdefault(ll, hh)
fig.legend(seen.values(), seen.keys(), frameon=False, loc="lower left", ncol=3, fontsize=10)
fig.suptitle(title + "  (absolute values; abs. error: lower is better)", x=0.01, ha="left", color=INK, fontsize=12)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(stem + ".png", dpi=150); print("saved", stem)
