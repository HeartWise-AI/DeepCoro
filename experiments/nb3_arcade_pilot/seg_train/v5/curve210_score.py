"""prereg_curve210.md: scoring and performance-versus-data figure. python curve210_score.py [--smoke]"""
import sys, json, time, numpy as np; sys.path.insert(0, "/volume/DeepCoro/experiments/step3"); from integrated_model import SEGMENT_CLASSES as SC
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
SMK = "--smoke" in sys.argv; O = "runs/curve210" + ("_smoke" if SMK else ""); A = [0, 21, 42, 84, 168]; S = 1 if SMK else 3; z = np.load(f"{O}/meta210.npz"); N = 210; NM = list(SC); G2 = np.zeros(256, int)
for q, cs in enumerate(SC.values()):
    for c in cs: G2[c] = G2[c] or q + 1
REF = G2[z["ref"]]; Q = np.zeros((5, S, N, 512, 512), np.uint8); VAL = np.zeros((5, S, 5, 2)); seen = np.zeros((5, S, N), int)
for i, a in enumerate(A):
    for s in range(S):
        for f in range(5): d = np.load(f"{O}/n{a}_f{f}_s{s}.npz"); Q[i, s, d["te"]] = G2[d["pred"]]; seen[i, s, d["te"]] += 1; VAL[i, s, f] = d["val"]
assert (seen == 1).all(); BR = np.isin(np.arange(20), [NM.index(b) + 1 for b in ("D1", "D2", "om1", "om2", "bx")]); R = np.full((2, 5, S, N), np.nan); seg = np.zeros((5, len(NM) + 1, 2))
for n in range(N):
    for s in range(S):
        k = (REF[n] > 0) & (Q[:, s, n] > 0).all(0); b = k & BR[REF[n]]
        for i in range(5):
            h = Q[i, s, n] == REF[n]; R[0, i, s, n] = h[k].mean() if k.any() else np.nan; R[1, i, s, n] = h[b].mean() if b.sum() >= 50 else np.nan
            seg[i, :, 0] += np.bincount(REF[n][k & h], minlength=len(NM) + 1); seg[i, :, 1] += np.bincount(REF[n][k], minlength=len(NM) + 1)
rng = np.random.default_rng(0)
def ci(x): x = x[np.isfinite(x)]; b = x[rng.integers(0, len(x), (5000, len(x)))].mean(1); return [round(float(v), 4) for v in (x.mean(), *np.percentile(b, [2.5, 97.5]))] + [len(x)]
M = np.nanmean(R, 2); L = np.arange(4) - 1.5; sl = np.tensordot(L, M[:, 1:], (0, 1)) / (L ** 2).sum(); K = ("all", "branch"); g = z["group"]
out = {"sizes": A, "share": {k: [ci(M[j, i]) for i in range(5)] for j, k in enumerate(K)}, "168_vs_84": {k: ci(M[j, 4] - M[j, 3]) for j, k in enumerate(K)}, "168_vs_0": {k: ci(M[j, 4] - M[j, 0]) for j, k in enumerate(K)}, "slope_per_doubling": {k: ci(sl[j]) for j, k in enumerate(K)},
       "blind_read_168_vs_0": {k: ci((M[j, 4] - M[j, 0])[g == 2]) for j, k in enumerate(K)}, "blind_read_share": [ci(M[0, i][g == 2]) for i in range(5)], "arcade_val": VAL.mean((1, 2)).round(4).tolist(), "per_segment": {NM[j]: [round(float(seg[i][j + 1, 0] / seg[i][j + 1, 1]), 3) for i in range(5)] + [int(sum((REF[n] == j + 1).any() for n in range(N)))] for j in range(len(NM)) if seg[0][j + 1, 1] > 0}}
out["confirmed"] = {k: out["168_vs_84"][k][1] > 0 and out["slope_per_doubling"][k][1] > 0 for k in K}; json.dump(out, open(f"curve210{'_smoke' if SMK else ''}.json", "w"), indent=1); print(json.dumps(out))
BG = "#fcfcfb"; fig, ax = plt.subplots(1, 3, figsize=(14, 4.8), facecolor=BG); V = VAL.mean((1, 2)) * 100
for p, t, k in ((ax[0], "Your images: all vessels", "all"), (ax[1], "Your images: side branches", "branch"), (ax[2], "ARCADE validation: average of 17 segments", None)):
    if k: v = np.array([x[:3] for x in out["share"][k]]) * 100; p.fill_between(A, v[:, 1], v[:, 2], color="#2a78d6", alpha=.13, lw=0); y = v[:, 0]; p.set_ylabel("Vessel pixels with the right name (%)")
    else: y = V[:, 0]; p.set_ylabel("Overlap with expert mask (Dice x 100)")
    p.plot(A, y, color="#2a78d6", lw=2, marker="o", ms=8, mec=BG); [p.annotate(f"{b:.1f}", (a, b), (0, 9), textcoords="offset points", ha="center", color="#0b0b0b") for a, b in zip(A, y)]
    lo, hi = p.get_ylim(); p.set_ylim(lo, hi + (hi - lo) * .08); p.set_xlim(-8, 180); p.set_xticks(A); p.set_xlabel("Number of your images used for training"); p.set_title(t, loc="left", fontsize=11); p.set_facecolor(BG); [p.spines[q].set_visible(False) for q in ("top", "right", "left")]; p.grid(axis="y", color="#e1e0d9", lw=.8); p.set_axisbelow(True); p.tick_params(length=0)
fig.suptitle(f"{'DRY RUN, NOT A RESULT. ' if SMK else ''}Performance versus number of your images\nSegmentation v5 · {time.strftime('%b %d, %Y', time.gmtime(time.time() - 5 * 3600))} · trained on 9,096 images plus 0 to 168 of yours", x=.01, ha="left", fontsize=13)
fig.text(.01, -.03, "Your images: 210 patients, always scored on images left out of training; 5 folds, 3 seeds. Band = 95% interval of the mean.", fontsize=9, color="#52514e"); fig.tight_layout(); fig.savefig(f"fig_curve210{'_smoke' if SMK else ''}.png", dpi=140, bbox_inches="tight", facecolor=BG)
