"""prereg_own_curve.md, scoring and figure."""
import sys, json, numpy as np; sys.path.insert(0, "/volume/DeepCoro/experiments/step3"); from integrated_model import SEGMENT_CLASSES as SC
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = "runs/own_curve"; A = ["0", "11", "22", "44", "all", "heavy"]; z = np.load(f"{O}/meta.npz"); N = len(z["fold"]); G2 = np.zeros(256, int); NM = list(SC)
for q, cs in enumerate(SC.values()):
    for c in cs: G2[c] = G2[c] or q + 1
REF = G2[z["ref"]]; Q = {a: np.zeros((3, N, 512, 512), np.uint8) for a in A}; VAL = {a: [] for a in A}; seen = {a: np.zeros((3, N), int) for a in A}
for a in A:
    for s in range(3):
        for f in range(5): d = np.load(f"{O}/{a}_f{f}_s{s}.npz"); Q[a][s, d["te"]] = G2[d["pred"]]; seen[a][s, d["te"]] += 1; VAL[a].append(d["val"])
assert all((v == 1).all() for v in seen.values()); st = G2[np.load(f"{O}/start.npy")]; BR = np.isin(np.arange(20), [NM.index(b) + 1 for b in ("D1", "D2", "om1", "om2", "bx")])
R = {a: {k: np.full((3, N), np.nan) for k in ("all", "branch")} for a in ["start"] + A}; seg = {a: np.zeros((len(NM) + 1, 2)) for a in R}
for i in range(N):
    for s in range(3):
        k = (REF[i] > 0) & (st[i] > 0)
        for a in A: k &= Q[a][s, i] > 0
        b = k & BR[REF[i]]
        for a in R:
            h = (st[i] if a == "start" else Q[a][s, i]) == REF[i]
            if k.any(): R[a]["all"][s, i] = h[k].mean()
            if b.sum() >= 50: R[a]["branch"][s, i] = h[b].mean()
            seg[a][:, 0] += np.bincount(REF[i][k & h], minlength=len(NM) + 1); seg[a][:, 1] += np.bincount(REF[i][k], minlength=len(NM) + 1)
rng = np.random.default_rng(0)
def ci(x): x = x[np.isfinite(x)]; b = x[rng.integers(0, len(x), (5000, len(x)))].mean(1); return [round(float(v), 4) for v in (x.mean(), *np.percentile(b, [2.5, 97.5]))] + [len(x)]
M = {a: {k: np.nanmean(R[a][k], 0) for k in ("all", "branch")} for a in R}; out = {"share": {a: {k: ci(M[a][k]) for k in M[a]} for a in R}, "val": {a: np.mean(VAL[a], 0).round(4).tolist() for a in A}}
for n, a, b in (("all_vs_44", "all", "44"), ("44_vs_22", "44", "22"), ("all_vs_0", "all", "0"), ("heavy_vs_all", "heavy", "all")): out[n] = {k: ci(M[a][k] - M[b][k]) for k in ("all", "branch")}
L = np.log2([11, 22, 44, 88]); L = L - L.mean(); out["slope_per_doubling"] = {k: ci(sum(l * M[a][k] for l, a in zip(L, ("11", "22", "44", "all"))) / (L ** 2).sum()) for k in ("all", "branch")}
left = z["side"] == 0; g = z["group"]; out["all_vs_44_subsets"] = {n: ci((M["all"]["all"] - M["44"]["all"])[m]) for n, m in (("left", left), ("right", ~left), ("branch_batches", g < 2), ("blind_read", g == 2))}
out["per_segment"] = {NM[j]: {a: round(float(seg[a][j + 1, 0] / seg[a][j + 1, 1]), 3) for a in R} | {"images": int(sum((REF[i] == j + 1).any() for i in range(N)))} for j in range(len(NM)) if seg["all"][j + 1, 1] > 0}
d = out["all_vs_44"]; out["verdict"] = "general" if d["all"][1] > 0 else "side branches only" if d["branch"][1] > 0 else "not with this recipe"; json.dump(out, open("own_curve.json", "w"), indent=1); print(json.dumps(out, indent=None))
BG = "#fcfcfb"; fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.8), facecolor=BG); x = [0, 1, 2, 3, 4]
for p, (k, t) in zip(ax, (("all", "All vessels"), ("branch", "Side branches (diagonals, marginals, ramus)"))):
    v = np.array([out["share"][a][k][:3] for a in A[:5]]) * 100; h = np.array(out["share"]["heavy"][k][:3]) * 100; p.fill_between(x, v[:, 1], v[:, 2], color="#2a78d6", alpha=.13, lw=0); p.plot(x, v[:, 0], color="#2a78d6", lw=2, marker="o", ms=8, mec=BG, label="Same training, more of your images"); p.errorbar([4.35], [h[0]], [[h[0] - h[1]], [h[2] - h[0]]], color="#eb6834", marker="D", ms=8, mec=BG, lw=2, ls="none", label="All images, 3x longer, more weight on them")
    for a, b in zip(x, v[:, 0]): p.annotate(f"{b:.1f}", (a, b), (0, 9), textcoords="offset points", ha="center", color="#0b0b0b")
    p.set_xticks(x, ["0", "11", "22", "44", "about 88"]); p.set_xlim(-.3, 4.7); p.set_xlabel("Your images used for training"); p.set_title(t, loc="left", fontsize=11); p.set_facecolor(BG); [p.spines[q].set_visible(False) for q in ("top", "right", "left")]; p.grid(axis="y", color="#e1e0d9", lw=.8); p.set_axisbelow(True); p.tick_params(length=0)
ax[0].set_ylabel("Vessel pixels with the right name (%)"); ax[0].legend(frameon=False, loc="lower right", fontsize=9); fig.suptitle("Does the network improve with more of your images? Scored on your images left out of training", x=.02, ha="left", fontsize=13); fig.text(.02, -.03, "110 images, 110 patients, 5 folds, 3 seeds. Band and bars = 95% interval of the mean across images; differences between sizes are tested pairwise.", fontsize=9, color="#52514e"); fig.tight_layout(); fig.savefig("fig_own_curve.png", dpi=140, bbox_inches="tight", facecolor=BG)
