"""Naming vs geometry (Robert 2026-12-19: "visually nano banana with prompt and atlas gives best results"). Uses existing pilot outputs, no calls.
For each GT segment pixel (25 classes): nearest predicted vessel pixel (any name, 255 counts as vessel) within TOL px ->
naming accuracy = share of GT pixels whose nearest predicted vessel carries the right name (among GT pixels with a vessel within TOL);
coverage = share of GT pixels with any predicted vessel within TOL. Per arm, macro over classes (all / branch). Paired bootstrap vs v4.
Usage: SPLIT=test N=50 python naming_score.py ARMS"""
import os, sys, numpy as np
from scipy import ndimage as ndi
sys.argv = [sys.argv[0], "score"] + sys.argv[1:]
H = "/volume/DeepCoro/experiments/nb3_arcade_pilot"; import importlib.util
spec = importlib.util.spec_from_file_location("pm", f"{H}/maskcond/pilot_maskcond.py"); pm = importlib.util.module_from_spec(spec); spec.loader.exec_module(pm)
from PIL import Image
ARMS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["P", "X", "M", "MX"]; TOL = 6; rd = pm.decoder(); BR = [9, 10, 15, 24, 16, 17, 20, 4, 21, 22, 23]
NI = pm.NI; KEYS = ARMS + ["v4"] + ["v4+" + a for a in ARMS] + ["v4geo/" + a for a in ARMS]; ACC = {a: np.full((NI, 26), np.nan) for a in KEYS}; COV = {a: np.full((NI, 26), np.nan) for a in KEYS}
DICE = {a: np.full((NI, 26), np.nan) for a in KEYS}
for i in range(NI):
    G = pm.gt(i); side = pm.info(i)[0]; preds = {"v4": pm.V4[i].astype(int)}
    for a in ARMS:
        f = f"{pm.OUT}/{a}/{i:03d}.png"
        if not os.path.exists(f): continue
        lab, _ = rd(np.array(Image.open(f).convert("RGB").resize((512, 512), Image.NEAREST)).astype(np.int64))
        if side in ("left", "right"): lab[(lab > 0) & (lab != 255) & ~np.isin(lab, pm.allowed_cats(side))] = 255
        preds[a] = lab.astype(int)
        v = pm.V4[i].astype(int); hyb = np.where(v > 0, v, preds[a]); preds["v4+" + a] = hyb  # hybrid: v4 where v4 draws, NB3 adds what v4 missed
        nb = preds[a]; named = (nb > 0) & (nb != 255); d2, (jy, jx) = ndi.distance_transform_edt(~named, return_indices=True)
        rn = np.where((v > 0) & (d2 <= TOL), nb[jy, jx], v); preds["v4geo/" + a] = rn  # [post hoc, 2026-12-19] v4 geometry, names from the nearest NB3 named pixel within TOL
    for a, p in preds.items():
        dist, (iy, ix) = ndi.distance_transform_edt(p == 0, return_indices=True); near = p[iy, ix]
        for c in range(1, 26):
            g = G == c
            if not g.any(): continue
            ok = g & (dist <= TOL); COV[a][i, c] = ok.sum() / g.sum(); q = p == c; DICE[a][i, c] = 2 * (g & q).sum() / (g.sum() + q.sum())
            if ok.sum(): ACC[a][i, c] = (near[ok] == c).mean()
def m(X, cols): return float(np.nanmean(np.nanmean(X[:, cols], 0)))
rng = np.random.default_rng(0); allc = list(range(1, 26))
print(f"{pm.SPLIT} n={NI} tol={TOL}px | arm: naming all / branch | coverage all / branch")
for a in KEYS: print(f"{a:6s}: {m(ACC[a], allc):.3f} / {m(ACC[a], BR):.3f} | {m(COV[a], allc):.3f} / {m(COV[a], BR):.3f} | Dice {m(DICE[a], allc):.3f} / {m(DICE[a], BR):.3f}")
for a in ARMS + ["v4+" + a for a in ARMS] + ["v4geo/" + a for a in ARMS]:
    for nm, cols in (("branch", BR), ("all", allc)):
        bs = [m(ACC[a][s], cols) - m(ACC["v4"][s], cols) for s in (rng.integers(0, NI, NI) for _ in range(1000))]
        print(f"naming {a} - v4 {nm}: {m(ACC[a], cols) - m(ACC['v4'], cols):+.3f} [{np.nanpercentile(bs, 2.5):+.3f}, {np.nanpercentile(bs, 97.5):+.3f}]")
