"""prereg_names_teacher.md.  score.py DEVICE A|B [--selftest]   A = networks before/after names on the 30 blind-read frames; B = the two decoders."""
import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)  # host memory-stall fix, must come before torch
import sys, json, os, warnings, numpy as np, pandas as pd, torch, cv2; warnings.simplefilter("ignore"); D, WH = sys.argv[1:3]; ST = "--selftest" in sys.argv
H = "/volume/DeepCoro/experiments/step3/v24_prep/names_teacher"; S3 = "/volume/DeepCoro/experiments/step3"; P = "/volume/DeepCoro/experiments/nb3_arcade_pilot"; BW = f"{P}/blind_read/work"; V = f"{P}/seg_train/v5"; M3 = "/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3"
K = pd.read_csv(f"{BW}/key_map.csv"); sd = pd.read_csv(f"{BW}/side30.csv"); sys.path[:0] = [S3]
from integrated_model import SEGMENT_CLASSES
grp = np.zeros(256, int)
for j, cs in enumerate(SEGMENT_CLASSES.values()):
    for c in cs: grp[c] = grp[c] or j + 1
names = list(SEGMENT_CLASSES); REF = []
for i in range(30):
    if ST: a = b = np.load(f"{BW}/v4_30_v2_side.npy")[i]
    else: a, b = [np.load(f"{BW}/export/{g}.npz")["mask"] for g in K[K.idx == i].global_key]
    e = grp[a]; REF.append(np.where((e > 0) & (e == grp[b]), e, 0).astype(np.uint8))
left = (sd.side == "left").to_numpy(); IF = np.random.default_rng(0).integers(0, 30, (5000, 30))
def compare(Q, a, b, others=()):
    out = {}; R = {k: np.full(30, np.nan) for k in Q}; seg = {g: {k: [0, 0] for k in Q} for g in names}; px = []
    for i in range(30):
        k = (REF[i] > 0) & (Q[a][i] > 0) & (Q[b][i] > 0); px.append(int(k.sum()))
        for m in Q:
            if k.any(): R[m][i] = (Q[m][i][k] == REF[i][k]).mean()
            for j, g in enumerate(names): z = k & (REF[i] == j + 1); seg[g][m][0] += int((Q[m][i][z] == j + 1).sum()); seg[g][m][1] += int(z.sum())
    d = R[b] - R[a]; ci = lambda x: [round(float(q), 4) for q in (np.nanmean(x), *np.nanpercentile(np.nanmean(x[np.random.default_rng(0).integers(0, len(x), (5000, len(x)))], 1), [2.5, 97.5]))]
    return dict(share={m: round(float(np.nanmean(R[m])), 4) for m in Q}, delta=ci(d), left=ci(d[left]), right=ci(d[~left]), frames=int(np.isfinite(d).sum()), per_segment={g: {m: round(v[m][0] / v[m][1], 2) for m in v} | {"px": v[a][1]} for g, v in seg.items() if v[a][1]})
if WH == "A":
    from PIL import Image
    argv = sys.argv; ns = {"__file__": f"{V}/train_v5.py", "__name__": "seg"}; sys.argv = ["train_v5.py", "A1", "0", D, "--smoke"]; src = open(f"{V}/train_v5.py").read(); exec(src[:src.index("AV = pd.read_csv")], ns); sys.argv = argv; VW = ns["VIEWS"]
    s = pd.read_csv(f"{M3}/v4_teacher_v2/side_view.csv"); s = s[s.labelled].reset_index(drop=True); pos = {f: i for i, f in enumerate(s.frame_id)}; XR = np.load(f"{M3}/private/raw512_labelled_order.npy", mmap_mode="r"); vw = pd.read_csv(f"{M3}/views.csv").set_index("frame_id"); z0 = lambda x: 0. if pd.isna(x) else float(x) / 90; Q = {}
    for nm, enc, w in (("before", "mit_b4", f"{V}/runs/A2_mit_b4_seed0/best.pt"), ("names40", "mit_b4", f"{V}/runs/names40_A3/best.pt"), ("v4_one", "mit_b2", "/media/data1/models/DeepCoro_Segmentation/v4_mitb2_cond_mhiN_20261214/weights/seed0/best.pt")):
        n = ns["Cond"](enc, None).to(D).eval(); n.load_state_dict(torch.load(w, map_location="cpu", weights_only=False)); o = []
        for f in sd.frame_id:
            q = s.iloc[pos[f]]; r = vw.loc[f]; c = [float(q.side == "right"), VW.index(q.pred_view if q.pred_view in VW else "Other"), z0(r.primary_angle), z0(r.secondary_angle)]
            with torch.no_grad(): p = n(torch.from_numpy(np.array(XR[pos[f]])).to(D)[None, None].float() / 255, torch.tensor([c], device=D, dtype=torch.float32)).argmax(1)[0].byte().cpu().numpy()
            o.append(grp[p])
        Q[nm] = o
    out = compare(Q, "before", "names40"); out["helps"] = bool(out["delta"][1] > 0)
else:
    from integrated_data import CachedMasks; from integrated_model import TokenMaskDecoder
    G = [g for g in names if g != "lvp"]; BR = ["D1", "D2", "om1", "om2", "bx", "pda", "posterolateral"]; DI = ["dist_lad", "dist_lcx", "dist_rca"]; va = CachedMasks(f"{S3}/v22_prep/cache_ej_v4teacher/manifest.json", "val"); REF = [cv2.resize(r, (224, 224), interpolation=cv2.INTER_NEAREST) for r in REF]; T, Q = {}, {}
    MZ = [dict(np.load(f"{S3}/v24_prep/decoder_screen/cache/samples/v3_{f}.npz")) for f in sd.frame_id]; W = {"U5": f"{H}/U5/run/best.pt", "U6": f"{H}/U6/run/best.pt"} if not ST else {"U5": f"{S3}/v24_prep/teacher_swap/T4/run/best.pt", "U6": f"{S3}/v24_prep/teacher_swap/T5/run/best.pt"}
    for a, p in W.items():
        m = TokenMaskDecoder(1024, 128).to(D).eval(); m.load_state_dict(torch.load(p, map_location="cpu", weights_only=False)["decoder"])
        def run(tok, im):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): return m(tok[None].to(D), im[None].to(D), (1, 14, 14)).float().argmax(2)[0, 0].cpu().numpy()
        t = np.full((len(va), len(G)), np.nan)
        for i in range(len(va)):
            b = va[i]; q = run(b["tokens"], b["frames"]); y = b["target"][0].numpy()
            for j, g in enumerate(G):
                u, c = np.isin(y, SEGMENT_CLASSES[g]), np.isin(q, SEGMENT_CLASSES[g])
                if u.any(): t[i, j] = 2 * (u & c).sum() / (u.sum() + c.sum())
        T[a] = t; Q[a] = [grp[run(torch.from_numpy(z["tokens"].astype(np.float32)), torch.from_numpy(z["image"].copy()).float()[None] / 255)] for z in MZ]
    out = compare(Q, "U5", "U6"); IX = np.random.default_rng(0).integers(0, len(va), (2000, len(va))); f = lambda t, gs: np.nanmean(np.nanmean(t[:, [G.index(g) for g in gs]], 0))
    for n, gs in (("macro17", G), ("branch", BR), ("distal", DI)): x = [f(T["U6"][i], gs) - f(T["U5"][i], gs) for i in IX]; out[n] = {"U5": round(float(f(T["U5"], gs)), 4), "U6": round(float(f(T["U6"], gs)), 4), "delta": [round(float(q), 4) for q in (f(T["U6"], gs) - f(T["U5"], gs), *np.percentile(x, [2.5, 97.5]))]}
    out["per_arcade"] = {a: dict(zip(G, np.nanmean(T[a], 0).round(3).tolist())) for a in T}; out["new_teacher"] = bool(out["delta"][1] > 0 and all(out[n]["delta"][0] >= -.01 for n in ("macro17", "branch", "distal")))
out["selftest"] = ST; print(json.dumps(out, indent=1)[:200] if ST else json.dumps(out, indent=1))
if not ST: json.dump(out, open(f"{H}/result_{WH}.json", "w"), indent=1)
