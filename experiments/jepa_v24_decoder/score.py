"""T5 vs T4 (prereg_teacher_swap.md): ARCADE VAL Dice and right names on the 40 reader-corrected MHI frames."""
import sys, glob, re, json, warnings, numpy as np, pandas as pd, torch, cv2; warnings.simplefilter("ignore"); D = sys.argv[1]
S3 = "/volume/DeepCoro/experiments/step3"; B = "/volume/DeepCoro/experiments/nb3_arcade_pilot/branch_annot"; H = f"{S3}/v24_prep/teacher_swap"; sys.path[:0] = [S3, f"{B}/../blind_read"]
from integrated_data import CachedMasks; from integrated_model import TokenMaskDecoder, SEGMENT_CLASSES
A = sys.argv; sys.argv = ["x"]; from labelbox_blind import TOOLS; sys.argv = A
G = [g for g in SEGMENT_CLASSES if g != "lvp"]; BR = ["D1", "D2", "om1", "om2", "bx", "pda", "posterolateral"]; DI = ["dist_lad", "dist_lcx", "dist_rca"]; va = CachedMasks(f"{S3}/v22_prep/cache_ej_v4teacher/manifest.json", "val")
P = {"T4": f"{H}/T4/run/best.pt", "T5": f"{H}/T5/run/best.pt", "longW": f"{S3}/v24_prep/decoder_screen/longW/best.pt"}; grp = np.zeros(256, int)
for j, (g, cs) in enumerate(SEGMENT_CLASSES.items()):
    for c in cs: grp[c] = grp[c] or j + 1
N = {re.sub('[^A-Za-z0-9]+', '_', v).strip('_'): c for c, v in TOOLS.items()}; K = pd.read_csv(f"{B}/work/selection.csv").set_index("global_key"); keys = sorted({f.split("/")[-1].split("__")[0] for f in glob.glob(f"{B}/work/export/*.npy")}); ER = []
for k in keys:
    e = np.zeros((512, 512), np.uint8)
    for f in glob.glob(f"{B}/work/export/{k}__*.npy"): e[np.load(f)] = N[f.split("__")[1]]
    ER.append(cv2.resize(e, (224, 224), interpolation=cv2.INTER_NEAREST))
MZ = [dict(np.load(f"{S3}/v24_prep/decoder_screen/cache/samples/v3_{K.loc[k].frame_id}.npz")) for k in keys]; T, Q = {}, {}
for a, p in P.items():
    m = TokenMaskDecoder(1024, 128).to(D).eval(); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=False)["decoder"])
    def run(tok, im):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): return m(tok[None].to(D), im[None].to(D), (1, 14, 14)).float().argmax(2)[0, 0].cpu().numpy()
    t = np.full((len(va), len(G)), np.nan)
    for i in range(len(va)):
        b = va[i]; q = run(b["tokens"], b["frames"]); y = b["target"][0].numpy()
        for j, g in enumerate(G):
            u, c = np.isin(y, SEGMENT_CLASSES[g]), np.isin(q, SEGMENT_CLASSES[g])
            if u.any(): t[i, j] = 2 * (u & c).sum() / (u.sum() + c.sum())
    T[a] = t; Q[a] = [run(torch.from_numpy(z["tokens"].astype(np.float32)), torch.from_numpy(z["image"].copy()).float()[None] / 255) for z in MZ]
rng = np.random.default_rng(0); IX = rng.integers(0, len(va), (2000, len(va))); IF = rng.integers(0, len(keys), (5000, len(keys))); f = lambda t, gs: np.nanmean(np.nanmean(t[:, [G.index(g) for g in gs]], 0)); out = {"n_val": len(va), "n_mhi": len(keys)}
for n, gs in (("macro17", G), ("branch", BR), ("distal", DI)): out[n] = {**{a: round(float(f(T[a], gs)), 4) for a in P}, "T5-T4": [round(float(x), 4) for x in (f(T["T5"], gs) - f(T["T4"], gs), *np.percentile([f(T["T5"][i], gs) - f(T["T4"][i], gs) for i in IX], [2.5, 97.5]))]}
R = {a: [] for a in ("T4", "T5")}; seg = {g: {"T4": [0, 0], "T5": [0, 0]} for g in SEGMENT_CLASSES}
for i, e in enumerate(ER):
    k = (e > 0) & (Q["T4"][i] > 0) & (Q["T5"][i] > 0)
    for a in R:
        ok = grp[Q[a][i]] == grp[e]; R[a].append(ok[k].mean())
        for j, g in enumerate(SEGMENT_CLASSES): z = k & (grp[e] == j + 1); seg[g][a][0] += int(ok[z].sum()); seg[g][a][1] += int(z.sum())
d = np.array(R["T5"]) - np.array(R["T4"]); out["mhi_right_name"] = {**{a: round(float(np.mean(R[a])), 4) for a in R}, "T5-T4": [round(float(x), 4) for x in (d.mean(), *np.percentile(d[IF].mean(1), [2.5, 97.5]))]}
out["per_arcade"] = {a: dict(zip(G, np.nanmean(T[a], 0).round(3).tolist())) for a in P}; out["per_mhi"] = {g: {a: round(v[a][0] / v[a][1], 2) for a in v} for g, v in seg.items() if v["T4"][1]}
o = out; ci = lambda n: o[n]["T5-T4"]; out["T5_candidate"] = bool((ci("branch")[1] > 0 or ci("macro17")[1] > 0) and ci("distal")[0] >= -.01 and ci("mhi_right_name")[0] >= -.01); json.dump(out, open(f"{H}/scores.json", "w"), indent=1)
for k, v in out.items(): print(k, json.dumps(v))
