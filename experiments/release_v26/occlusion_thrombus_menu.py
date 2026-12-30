"""Robert, 2026-12-29: can the '100% occluded' and thrombus cuts be lowered a bit, and at what false-alarm cost? Validation only, model v26 vs v19.2 as it runs now."""
import sys; sys.argv = ["x"]
import json, numpy as np, pandas as pd, fit_release as F
O = "/volume/DeepCoro/experiments/step3/release_v26/"; S = "/volume/DeepCoro/experiments/step3/"; new = F.read(O + "v26_val_predictions.parquet"); old = F.read(S + "integrated_v19_occluded_v16e2_run1/epoch_02_val/val_predictions.parquet").reindex(new.index)
vs = pd.read_parquet("/volume/DeepCoro/experiments/cohorts/curated_unified_v13/val_studies.parquet"); vs = vs[~vs.uid.str.contains("::")].set_index("uid").reindex(new.index); pat = pd.factorize(vs.patient_id_anon)[0]; n = pat.max() + 1; N = len(new); W = np.stack([np.bincount(r, minlength=n) for r in np.random.default_rng(0).integers(0, n, (1000, n))]).astype(float)
ref = vs[[f"{g}_stenosis" for g in F.EPI]].to_numpy(float); G = [g for g in F.SEGS if g != "lvp"]; T = F.lesion_labels().reindex(new.index)[[f"{g}_thrombus" for g in G]].to_numpy(float)
R = {}
def row(P, Y, ok, c):
    f, y = (P > c) & ok, (Y == 1) & ok; tp, fp = (f & y).sum(1), (f & ~y).sum(1); b = lambda x: W @ np.bincount(pat, x, n); q = lambda a: [round(float(v), 4) for v in np.nanpercentile(a, [2.5, 97.5])]
    return dict(cut=c, found=round(float(tp.sum() / y.sum()), 4), found_ci=q(b(tp) / b(y.sum(1))), right=round(float(tp.sum() / max(f.sum(), 1)), 4), right_ci=q(b(tp) / b(f.sum(1))), true=int(tp.sum()), false=int(fp.sum()), false_per_100_exams=round(100 * fp.sum() / N, 2), exams_with_false_pct=round(100 * float((fp > 0).mean()), 2), false_pct_of_negatives=round(100 * float(fp.sum() / (ok & ~y).sum()), 3))
for name, P, Q, Y, cuts, live in (("occlusion", "_occluded", F.EPI, np.where(np.isfinite(ref), (ref >= 99) * 1., np.nan), (.3, .35, .4, .45, .5, .55), .5), ("thrombus", "_lesion_thrombus", G, T, (.05, .1, .15, .2, .25, .3, .35, .4), .4)):
    ok = np.isfinite(Y); a, b = new[[g + P for g in Q]].to_numpy(float), old[[g + P for g in Q]].to_numpy(float); R[name] = dict(positives=int((Y == 1).sum()), segments=int(ok.sum()), production=row(b, Y, ok, live), new=[row(a, Y, ok, c) for c in cuts]); print("\n", name, R[name]["positives"], "of", R[name]["segments"]); print("live v19.2", R[name]["production"]); [print(r) for r in R[name]["new"]]
    if name == "occlusion":
        for c in cuts: f = (a > c) & ok & (Y == 0); x = ref[f]; print(c, "wrong displays: reported 90-98", int((x >= 90).sum()), "70-89", int(((x >= 70) & (x < 90)).sum()), "below 70", int((x < 70).sum()), "of which 0%", int((x == 0).sum()))
        for g in ("dist_lad", "dist_lcx", "dist_rca", "pda", "posterolateral"): j = Q.index(g); print(g, "occluded", int((Y[:, j] == 1).sum()), {c: (int(((a[:, j] > c) & (Y[:, j] == 1)).sum()), int(((a[:, j] > c) & (Y[:, j] == 0)).sum())) for c in (.35, .4, .45, .5)}, "(found, false)")
json.dump(R, open("occlusion_thrombus_menu.json", "w"), indent=1)
