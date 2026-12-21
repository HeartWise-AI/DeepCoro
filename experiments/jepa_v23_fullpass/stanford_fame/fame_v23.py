"""Stanford FAME 3, 50 error-enriched review cases: descriptive row for v16.1, v19.2, the locked v21 models, v22 epoch 4 and v23 epochs (Robert 2026-12-18)
(prereg_v21 amendment 2026-12-15 17:18 ET). Left-coronary cines (as the Stanford models used) and all cines.
Reports predicted-FFR r and absolute error vs measured FFR, and the call predicted FFR <= .80 vs measured FFR <= .80
(counts only). No AUROC, cut-off or calibration: the 50 are enriched on the Stanford ensemble's errors.
Usage: python fame_v23.py  -> fame_v23.json, fame_v23.md, fame_v23.png/pdf"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/root/.claude/skills/heartwise-figures"); import hw_figures as hw

H = Path("/volume/DeepCoro/experiments/step3/v21_stanford_fame"); H2 = Path(__file__).resolve().parent  # v23: v21 predictions reused, v22/v23 new
D = Path("/media/data1/datasets/external_validations/DeepCoro/Stanford_FAME3_review50_2026-12-05/share_rob_fame3")
M5 = H.parent / "ffr_hillclimb_m5"
MODELS = {"v16.1": M5 / "pred_v16_{s}.csv", "v19.2 (production)": H / "pred_v19_{s}.csv",
          "v21 control, epoch 2": H / "pred_ctl_e1_{s}.csv", "v21 new masks, epoch 1": H / "pred_new_e0_{s}.csv",
          "v22 epoch 4": H2 / "pred_v22_e3_{s}.csv", "v23 epoch 1": H2 / "pred_v23_e0_{s}.csv", "v23 epoch 2": H2 / "pred_v23_e1_{s}.csv", "v23 epoch 3": H2 / "pred_v23_e2_{s}.csv",
          "v23 epoch 4": H2 / "pred_v23_e3_{s}.csv"}
lab = pd.read_csv(D / "labels.csv")
rng = np.random.default_rng(0)


def boot(f, n, B=2000):
    v = [f(rng.integers(0, n, n)) for _ in range(B)]
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


out = {"population": "50 FAME 3 review cases (all 5 TN, 5 FN, 18 FP, 22 TP of the Stanford ensemble): error-enriched, descriptive only",
       "n_abnormal": int(lab.abnormal.sum()), "models": {}}
for name, pat in MODELS.items():
    for s in ("left", "all"):
        f = Path(str(pat).format(s=s))
        if not f.exists():
            continue
        p = pd.read_csv(f); m = lab.merge(p, left_on="case", right_on="study_id")
        assert "error" not in m or m["error"].isna().all()
        y, x, a, c = m.ffr_measured.to_numpy(), m.ffr.to_numpy(), m.abnormal.astype(int).to_numpy(), (m.ffr.to_numpy() <= .80).astype(int)  # same rule for every model: predicted FFR <= .80
        r = float(np.corrcoef(x, y)[0, 1]); mae = float(np.mean(np.abs(x - y)))
        out["models"].setdefault(name, {})[s] = {
            "n": int(len(m)), "r": r, "r_ci": boot(lambda i: np.corrcoef(x[i], y[i])[0, 1], len(m)),
            "mae": mae, "mae_ci": boot(lambda i: np.mean(np.abs(x[i] - y[i])), len(m)),
            "abnormal_called_of_abnormal": f"{int((c & a).sum())}/{int(a.sum())}",
            "normal_called_of_normal": f"{int(((1 - c) & (1 - a)).sum())}/{int((1 - a).sum())}",
            "pred": x.tolist(), "measured": y.tolist()}
(H2 / "fame_v23.json").write_text(json.dumps(out, indent=1))
L = ["# Stanford FAME 3, 50 review cases (error-enriched, descriptive only)", "",
     "| Model | Cines | r (95% CI) | Abs. error (95% CI) | Abnormal called / abnormal | Normal called / normal |", "|---|---|---|---|---|---|"]
for n, d in out["models"].items():
    for s, e in d.items():
        L.append(f"| {n} | {s} | {e['r']:.2f} ({e['r_ci'][0]:.2f}, {e['r_ci'][1]:.2f}) | {e['mae']:.3f} ({e['mae_ci'][0]:.3f}, {e['mae_ci'][1]:.3f}) | "
                 f"{e['abnormal_called_of_abnormal']} | {e['normal_called_of_normal']} |")
(H2 / "fame_v23.md").write_text("\n".join(L) + "\n"); print("\n".join(L))

hw.apply_style()
cols = {"v16.1": hw.SLATE, "v19.2 (production)": hw.REF, "v21 control, epoch 2": hw.TEAL, "v21 new masks, epoch 1": "#9aa5b1", "v22 epoch 4": "#e8a0a0", "v23 epoch 1": "#c97b84", "v23 epoch 2": "#b05a68", "v23 epoch 3": "#8e3b4a", "v23 epoch 4": hw.OURS}
names = [n for n in MODELS if n in out["models"] and "left" in out["models"][n]]
fig, axes = plt.subplots(1, len(names), figsize=(3.2 * len(names), 3.6), sharex=True, sharey=True)
for ax, n, L_ in zip(np.atleast_1d(axes), names, "ABCDEF"):
    e = out["models"][n]["left"]; y, x = np.array(e["measured"]), np.array(e["pred"])
    ax.axhline(.80, color="#999", lw=.7, ls="--"); ax.axvline(.80, color="#999", lw=.7, ls="--")
    ax.plot([.4, 1.0], [.4, 1.0], color="#bbb", lw=.7)
    ax.scatter(y, x, s=16, color=cols[n], edgecolor="white", lw=.4)
    ax.set_title(f"{n}\nr = {e['r']:.2f}, abs. error {e['mae']:.3f}", fontsize=8)
    ax.set_xlabel("Measured FFR"); hw.panel_label(ax, L_)
np.atleast_1d(axes)[0].set_ylabel("Predicted FFR")
fig.suptitle("Stanford FAME 3, 50 review cases (error-enriched, descriptive), left-coronary cines", y=1.03)
hw.stamp(fig, "v21 locked, v22 epoch 4, v23 epochs 1-4 (not selected) | 2026-12-20 ET | no AUROC or calibration on an error-enriched set")
fig.tight_layout(); hw.save(fig, str(H2 / "fame_v23"))
