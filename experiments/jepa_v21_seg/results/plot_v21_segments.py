"""v21 per-segment figure (Robert 2026-12-15: always show distal vessels, diagonals, marginals, PDA, LVP).
Paired change vs v19.2 with 95% CI (patient bootstrap). Usage: plot_v21_segments.py RESULT_JSON OUT_PNG TITLE MODEL[:label] ..."""
import json, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
SEG = [("dist_rca", "Distal RCA"), ("pda", "PDA"), ("posterolateral", "Posterolateral (RCA)"), ("lvp", "LVP"),
       ("dist_lad", "Distal LAD"), ("D1", "First diagonal"), ("D2", "Second diagonal"),
       ("dist_lcx", "Distal LCx"), ("om1", "First marginal"), ("om2", "Second marginal")]
res, out, title = json.load(open(sys.argv[1])), sys.argv[2], sys.argv[3]
models = [m.split(":", 1) for m in sys.argv[4:]]; cols = [BLUE, ORANGE]
fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), sharey=True)
for ax, (pre, xl, lim) in zip(axes, [("seg_auroc_", "Stenosis ≥70%: AUROC change", 0.06), ("seg_r_", "Stenosis %: r change (imaged)", 0.08)]):
    for si, (m, lab) in enumerate(models):
        M = res["models"][m]; off = 0.15 - 0.3 * si
        for i, (g, _) in enumerate(SEG):
            y = len(SEG) - 1 - i + off; k = pre + g
            if k not in M:
                if si == 0: ax.text(0, len(SEG) - 1 - i, "LVP is not in the stenosis % score", ha="center", va="center", color=MUTED, fontsize=8.5)
                continue
            d, lo, hi = M[k]["minus_v19"]
            ax.plot([max(lo, -lim), min(hi, lim)], [y, y], color=cols[si], lw=2, solid_capstyle="round")
            ax.plot(d, y, "o", color=cols[si], ms=7, mec="white", mew=1.5, label=lab if i == 0 else None)
            ax.text(lim * 0.99, y, f"{d:+.3f}", va="center", ha="right", color=INK, fontsize=8.5)
    ax.axvline(0, color=INK, lw=1); ax.set_xlim(-lim, lim); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True); ax.set_xlabel(xl + " vs v19.2 (95% CI)")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
ref = res["models"]["v19"]
axes[0].set_yticks(range(len(SEG)))
axes[0].set_yticklabels([f"{n}  (v19.2 {ref['seg_auroc_'+g]['point']:.2f})" for g, n in SEG][::-1])
axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.09), fontsize=9)
fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11); fig.tight_layout(); fig.savefig(out, dpi=160); print("saved", out)
