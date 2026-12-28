"""Mask Dice against human labels, merged A with refitted masks, 17 segments, paired image bootstrap (2,000)."""
import sys, json, numpy as np; S3 = "/volume/DeepCoro/experiments/step3"; O = f"{S3}/mask_compare_20261228"; sys.path[:0] = [f"{S3}/integrated_v23_run1/source"]
from integrated_model import SEGMENT_CLASSES as SC
z = np.load(f"{O}/data.npz"); ref, src, skip = z["ref"], z["src"], z["skip"]; M = ["production", "merged_A", "merged_A_new", "v24"]; P = {m: np.load(f"{O}/pred_{m}.npy") for m in M}
G = [g for g in SC if g != "lvp"]; GRP = {"all17": G, "branch": ["D1", "D2", "om1", "om2", "bx", "pda", "posterolateral"], "distal": ["dist_lad", "dist_lcx", "dist_rca"]}
lut = np.zeros(256, int)
for j, cs in enumerate(SC.values()):
    for c in cs: lut[c] = lut[c] or j + 1
def tab(p, ix):
    t = np.full((len(ix), len(G)), np.nan); v = np.full(len(ix), np.nan); nm = np.full(len(ix), np.nan)
    for a, i in enumerate(ix):
        k = ~skip[i]; y, q = ref[i][k], p[i][k]
        for j, g in enumerate(G):
            u, c = np.isin(y, SC[g]), np.isin(q, SC[g])
            if u.any(): t[a, j] = 2 * (u & c).sum() / (u.sum() + c.sum())
        u, c = y > 0, q > 0; v[a] = 2 * (u & c).sum() / (u.sum() + c.sum()); b = u & c & (lut[y] > 0); nm[a] = (lut[y][b] == lut[q][b]).mean() if b.any() else np.nan
    return t, v, nm
out = {}
for s, ix in (("arcade", np.flatnonzero(src == "arcade")), ("mhi", np.flatnonzero(src != "arcade"))):
    T = {m: tab(P[m], ix) for m in M}; B = np.random.default_rng(0).integers(0, len(ix), (2000, len(ix))); r = {}
    F = {k: (lambda x, i, gs=gs: np.nanmean(np.nanmean(x[0][i][:, [G.index(g) for g in gs]], 0))) for k, gs in GRP.items()} | {"any_vessel": lambda x, i: np.nanmean(x[1][i]), "right_name": lambda x, i: np.nanmean(x[2][i])}; al = np.arange(len(ix))
    for k, f in F.items():
        r[k] = {m: round(float(f(T[m], al)), 4) for m in M}
        for a, b in (("merged_A", "production"), ("v24", "production"), ("merged_A_new", "merged_A"), ("merged_A_new", "v24")): r[k][f"{a}-{b}"] = [round(float(x), 4) for x in (f(T[a], al) - f(T[b], al), *np.nanpercentile([f(T[a], i) - f(T[b], i) for i in B], [2.5, 97.5]))]
    r["per_segment"] = {g: {m: round(float(np.nanmean(T[m][0][:, j])), 3) for m in M} | {"n": int(np.isfinite(T["production"][0][:, j]).sum())} for j, g in enumerate(G)}; r["n"] = len(ix); out[s] = r
same = {s: round(float((P["production"] == P["merged_A"])[i][(P["production"][i] > 0) | (P["merged_A"][i] > 0)].mean()), 4) for s, i in (("arcade", src == "arcade"), ("mhi", src != "arcade"))}; out["merged_same_vessel_pixels_as_production"] = same
json.dump(out, open("result_newA.json", "w"), indent=1)
for s in ("arcade", "mhi"):
    print("==", s, out[s]["n"]); [print(k, out[s][k]) for k in ("any_vessel", "right_name", "all17", "branch", "distal")]; [print("  ", g, v) for g, v in out[s]["per_segment"].items()]
print(same)
