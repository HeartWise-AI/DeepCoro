import sys, json; sys.path.insert(0, "/volume/wt/DeepCoro-jepa-v21/experiments/jepa_v22_rebuild")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
try:
    import hw_figures as hw; hw.apply_style(); OURS, SLATE, REF = hw.OURS, hw.SLATE, hw.REF
except Exception: OURS, SLATE, REF = "#c0392b", "#5d6d7e", "#9aa5ad"
rows = [("2023 #1 TideSing", .4503, REF), ("2023 #2 Medipixel", .4449, REF), ("v4 + presence classifier", .4363, OURS),
        ("2023 #3 NUteam", .4289, REF), ("HeartWise 2023 entry", .4173, SLATE), ("Previous seg + presence classifier", .4153, SLATE),
        ("v4 + per-class cut-offs", .4104, OURS), ("v4 + one cut-off (800 px)", .2968, OURS), ("v4 raw", .1259, OURS)]
fig, ax = plt.subplots(figsize=(7.6, 3.8))
for i, (n, v, c) in enumerate(rows):
    ax.barh(i, v, color=c, height=.65); ax.text(v + .005, i, f"{v:.3f}", va="center", fontsize=8)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=8); ax.invert_yaxis(); ax.set_xlim(0, .52)
ax.set_xlabel("Official ARCADE score (per-image F1, 25 classes), test, 300 images")
ax.set_title("Official ARCADE metric; post-processing tuned on ARCADE val only", fontsize=9)
plt.tight_layout(); plt.savefig("official_arcade.png", dpi=200); print("ok")
