"""FFR / iFR by LAD wire position, absolute values with 95% CI. Usage: plot_pressure.py RESULT_JSON OUT_PNG TITLE MODEL:label ..."""
import json, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
GRAY, BLUE, ORANGE, INK, MUTED, GRID = "#9a9a9a", "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
R = json.load(open(sys.argv[1])); M = R["models"]; n = R["n_pressure"]
models = [("v19", "v19.2")] + [tuple(m.split(":", 1)) for m in sys.argv[4:]]; cols = [GRAY, BLUE, ORANGE]
rows = [(t, pos, f"{nm}, {pn}") for t, nm in (("T3_ffr", "FFR"), ("T4_ifr", "iFR")) for pos, pn in (("", "LAD all"), ("_prox_lad", "proximal LAD"), ("_mid_lad", "mid LAD"))]
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharey=True)
for ax, (q, lab) in zip(axes, [("auroc", "Abnormal: AUROC"), ("r", "Value: r"), ("mae", "Value: abs. error (lower is better)")]):
    for si, (m, ml) in enumerate(models):
        for i, (t, pos, _) in enumerate(rows):
            v = M[m].get(f"{t}_{q}{pos}"); y = len(rows) - 1 - i + 0.22 - 0.22 * si
            if not isinstance(v, dict) or v["point"] != v["point"]: continue
            lo, hi = v["ci"]; ax.plot([lo, hi], [y, y], color=cols[si], lw=1.6, alpha=.8)
            ax.plot(v["point"], y, "o", color=cols[si], ms=6, mec="white", mew=1, label=ml if i == 0 else None)
    ax.set_title(lab, loc="left", fontsize=10, color=INK); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axes[0].set_yticks(range(len(rows))); axes[0].set_yticklabels([r[2] for r in rows][::-1])
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, loc="lower left", ncol=3)
fig.suptitle(f"{sys.argv[3]}  (n = {n['FFR']} FFR, {n['iFR']} iFR; 95% CI, patient bootstrap)", x=0.01, ha="left", color=INK, fontsize=11)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(sys.argv[2], dpi=160); print("saved")
