"""Training loss vs cumulative training exams (log scale) for every DeepCORO-JEPA run (Robert 2026-12-18).
Reads train/loss_recent from each run's training.log. x = study visits since the run's starting point in the chain
(lineage offsets as in scaling_curve.py; v21 arms start at v19.2 = 99,500; v22 from EchoJEPA at 0; v23 at v22 epoch 4 = 16,000).
Caveat: the total loss is not the same sum across runs (heads added over the lineage; v15+ add anchor/distillation terms;
v22/v23 have none), so levels compare only within a run or between runs with the same terms."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/root/.claude/skills/heartwise-figures"); import hw_figures as hw
S = Path("/volume/DeepCoro/experiments/step3"); R = Path(__file__).parent / "results"
CHAIN = [("v3", "integrated_v3_crop320x4_run1", 0), ("v4", "integrated_v4_curated_peak_s2_run1", 6000),
         ("v6", "integrated_v6_curated_peak_s2_mse_run1", 12000), ("v8", "integrated_v8_curated_peak_s2_mse_long_run1", 18000),
         ("v9", "integrated_v9_curated_peak_s2_mse_weakseg_run1", 25500), ("v11", "integrated_v11_lesionhead_run1", 33000),
         ("v13", "integrated_v13_unified_run1", 48000), ("v14", "integrated_v14_lesionpooler_run1", 55500),
         ("v15", "integrated_v15_anchor_postpci_run1", 67500), ("v16", "integrated_v16_distill_run1", 75500),
         ("v19", "integrated_v19_occluded_v16e2_run1", 87500)]
OTHER = [("v21 NEW", "integrated_v21_NEW_run1", 99500), ("v21 CTL", "integrated_v21_CTL_run1", 99500),
         ("v21 DESC", "integrated_v21_DESC_run1", 99500), ("v22", "integrated_v22_run1", 0), ("v23", "integrated_v23_run1", 16000)]

def read(run, off):
    spe = json.load(open(S / run / "run_config.json"))["training"]["steps_per_epoch"]; rows = []
    for l in (S / run / "training.log").read_text(errors="ignore").replace("\r", "\n").splitlines():
        if '"train/loss_recent"' not in l: continue
        try: d = json.loads(l[l.index("{"):])
        except Exception: continue
        rows.append((off + d["train/epoch"] * spe + d["train/study_position"], d["train/loss_recent"]))
    df = pd.DataFrame(rows, columns=["x", "loss"]).drop_duplicates("x").sort_values("x")
    df["smooth"] = df.loss.rolling(5, min_periods=1, center=True).mean(); return df

hw.apply_style()
fig, axes = plt.subplots(1, 2, figsize=(hw.WIDTHS.get("double", 7.2) * 1.5, 4.2))
ax = axes[0]
for i, (n, run, off) in enumerate(CHAIN):
    d = read(run, off); ax.plot(d.x.clip(lower=300), d.smooth, color=hw.SLATE, lw=1, alpha=.35 + .65 * i / len(CHAIN),
                                label="v3 → v19.2 lineage (warm-start chain)" if i == 0 else None)
    ax.annotate(n, (d.x.iloc[len(d) // 2], d.smooth.max()), fontsize=6, color=hw.SLATE, ha="center", va="bottom")
col = {"v21 NEW": hw.TEAL, "v21 CTL": "#7fbfb3", "v21 DESC": "#9aa5b1", "v22": "#e8a0a0", "v23": hw.OURS}
lab = {"v22": "v22 (restart from EchoJEPA, no distillation)", "v23": "v23 (v22 epoch 4 continued, full passes)"}
for n, run, off in OTHER:
    d = read(run, off); ax.plot(d.x.clip(lower=300), d.smooth, color=col[n], lw=1.6 if n in ("v22", "v23") else 1, label=lab.get(n, n))
ax.set_xscale("log"); ax.set_xlim(300, 300000); ax.set_xlabel("Training exams (study visits), log scale"); ax.set_ylabel("Training loss (rolling mean)")
ax.set_title("All runs: total training loss", fontsize=9); hw.panel_label(ax, "A"); ax.legend(fontsize=6.5, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.13))
ax = axes[1]
for n in ("v22", "v23"):
    run, off = [(r, o) for m, r, o in OTHER if m == n][0]; d = read(run, off)
    ax.plot(d.x, d.loss, color=col[n], lw=.5, alpha=.35); ax.plot(d.x, d.loss.rolling(60, min_periods=1, center=True).mean(), color=col[n], lw=1.8, label=lab[n])
for e in range(1, 10): ax.axvline(16000 + 13000 * e, color="#ccc", lw=.6, ls=":")
ax.set_xscale("log"); ax.set_xlim(300, 300000); ax.set_xlabel("Training exams since EchoJEPA, log scale"); ax.set_ylabel("Training loss")
ax.set_title("Same loss terms: v22 → v23 (dotted = v23 epoch ends)", fontsize=9); hw.panel_label(ax, "B"); ax.legend(fontsize=7, frameon=False)
hw.stamp(fig, "training.log train/loss_recent | loss sums differ across the lineage (heads, anchor/distillation terms); panel B is like-for-like")
fig.tight_layout(); hw.save(fig, str(R / "loss_curve"))
for n, run, off in CHAIN + OTHER:
    d = read(run, off); print(f"{n:9s} start {d.x.min():>7.0f} end {d.x.max():>7.0f} loss first {d.smooth.iloc[:5].mean():.3f} last {d.smooth.iloc[-5:].mean():.3f}")
