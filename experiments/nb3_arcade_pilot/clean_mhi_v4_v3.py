"""[v3 frames copy, 2026-12-19 prereg_v24 stage A: identical rules (ridge decode, FLOOR 64, 14b white within 60, side/dominance -> 255);
input mhi_keyframes_nb3/v3/nb3_25side, output v3/labels_clean_v4/ + .csv] MHI NB3 v3 label build v4 (2026-12-14) = v3 (clean_mhi_v3.py, unchanged) + 14b fix: white accepted only within 60 (Fable review #3, go). v3 docstring:
MHI NB3 v3 label build v3 (2026-12-14). Same as clean_mhi_v2.py steps 2-4 (side -> 255; SYNTAX Table 1 dominance-impossible -> 255,
no renaming) but with the RIDGE DECODE recommended by the Fable 5.2 (high) review of labels_clean_v2 (prototype proto_v3.py): v2's
nearest-colour decode + halo fix left most anti-aliasing rims (bright colour rim -> half-intensity sibling: 14 PL -> D1, mRCA -> pRCA)
and dropped 8-14% of painted vessel pixels (colours ~185-195 match no palette entry). Ridge decode: each coloured pixel (chroma >= 40)
takes the colour of the brightest coloured pixel in its 5x5 window; vessel = brightness >= FLOOR ridge and >= 0.5 x local ridge;
ridge colour -> nearest palette colour within 90, else 255 (vessel, no name).
Acceptance gates (review): D1 rim of 14 PL < 1% of D1 px; pRCA rim of mRCA < 2% of pRCA px; unlabelled coloured raw px < ~3%.
Usage: clean_mhi_v3.py stats FLOOR  (gates only, no files)  |  clean_mhi_v4.py write FLOOR  -> v2/labels_clean_v4/ + labels_clean_v4.csv"""
import sys, os, numpy as np, pandas as pd
from multiprocessing import Pool
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from segments25 import PAL, CATS, allowed_cats
P25 = np.array([PAL[c] for c, _, _ in CATS], np.int64); V2 = "/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3"; OUT = f"{V2}/labels_clean_v4"
MODE, FLOOR = sys.argv[1], int(sys.argv[2]); S8 = np.ones((3, 3))
S = pd.read_csv(f"{V2}/mhi_side_dominance.csv"); S = S[S.side.isin(["left", "right"])]
def ridge_decode(x, win=2, thr2=90 ** 2):
    V = x.max(-1); ch = V - x.min(-1); Vc = np.where(ch >= 40, V, 0); lin = np.arange(512 * 512).reshape(512, 512)
    enc = ndi.maximum_filter(Vc * (1 << 18) + lin, size=2 * win + 1, mode="constant", cval=0)
    best = enc >> 18; idx = np.where(best == Vc, lin, enc & ((1 << 18) - 1))
    mask = (best >= FLOOR) & (Vc >= 0.5 * best) & (Vc > 0); rc = x.reshape(-1, 3)[idx]
    key = (rc[..., 0] << 16) | (rc[..., 1] << 8) | rc[..., 2]; u, inv = np.unique(key[mask], return_inverse=True)
    d2 = ((np.stack([u >> 16, (u >> 8) & 255, u & 255], 1)[:, None, :] - P25) ** 2).sum(-1)
    W = 24  # class 25 (14b) is white (255,255,255): accept only within 60 (Fable review #3: within 90 white captured pale OM2/dLCx/OM1 blends, 14b x9)
    d2[:, W] = np.where(d2[:, W] < 3600, d2[:, W], 1 << 40)
    lu = np.where(d2.min(-1) < thr2, d2.argmin(-1) + 1, 255).astype(np.uint8); lab = np.zeros((512, 512), np.uint8); lab[mask] = lu[inv.ravel()]
    return lab, (ch >= 40) & (V >= 90)
def rim(lab, b, s): return int((ndi.binary_dilation(lab == b, structure=S8) & (lab == s)).sum())
def f(a):
    fid, side, dom = a
    src = next((d for d in ("nb3_25side",) if os.path.exists(f"{V2}/{d}/{fid}_r0.png")), None)
    if src is None: return None
    x = np.array(Image.open(f"{V2}/{src}/{fid}_r0.png").convert("RGB").resize((512, 512), Image.NEAREST)).astype(np.int64)
    lab, painted = ridge_decode(x); named = (lab > 0) & (lab != 255)
    side_bad = named & ~np.isin(lab, allowed_cats(side)); dom_bad = named & ~side_bad & ~np.isin(lab, allowed_cats(side, dom))
    r = dict(frame_id=fid, side=side, dominance=dom, source=src, vessel_px=int((lab > 0).sum()), unnamed_ridge_px=int((lab == 255).sum()),
             side_silenced_px=int(side_bad.sum()), dominance_silenced_px=int(dom_bad.sum()), painted_px=int(painted.sum()),
             painted_unlabelled_px=int((painted & (lab == 0)).sum()), rim14_d1=rim(lab, 17, 9), n_d1=int((lab == 9).sum()),
             rim_mrca_prca=rim(lab, 2, 1), n_prca=int((lab == 1).sum()), n14b=int((lab == 25).sum()), n_components=int(ndi.label(lab > 0, structure=S8)[1]))
    lab[side_bad | dom_bad] = 255
    if MODE == "write": tmp = f"{OUT}/{fid}.tmp.png"; Image.fromarray(lab).save(tmp, format="PNG"); os.replace(tmp, f"{OUT}/{fid}.png")
    return r
if __name__ == "__main__":
    assert MODE in ("stats", "write"); os.makedirs(OUT, exist_ok=True) if MODE == "write" else None
    with Pool(16) as p: D = pd.DataFrame([r for r in p.map(f, list(zip(S.frame_id, S.side, S.dominance)), chunksize=8) if r])
    L, R = D[D.side == "left"], D[D.side == "right"]
    print(f"FLOOR {FLOOR}: D1 rim of 14 PL {100 * L.rim14_d1.sum() / max(L.n_d1.sum(), 1):.2f}% (gate <1) | pRCA rim of mRCA {100 * R.rim_mrca_prca.sum() / max(R.n_prca.sum(), 1):.2f}% (gate <2) | "
          f"painted unlabelled {100 * D.painted_unlabelled_px.sum() / D.painted_px.sum():.2f}% (gate <~3) | side-silenced left {100 * L.side_silenced_px.sum() / L.vessel_px.sum():.2f}% right {100 * R.side_silenced_px.sum() / R.vessel_px.sum():.2f}% | "
          f"dominance-silenced px {int(D.dominance_silenced_px.sum())} in {int((D.dominance_silenced_px > 0).sum())} frames | unnamed ridge {100 * D.unnamed_ridge_px.sum() / D.vessel_px.sum():.2f}% | components/frame median {D.n_components.median():.0f} | vessel px {int(D.vessel_px.sum())} | 14b px {int(D.n14b.sum())} (v2 16,055; v3 138,923)", flush=True)
    if MODE == "write": D.to_csv(f"{OUT}.csv.tmp", index=False); os.replace(f"{OUT}.csv.tmp", f"{OUT}.csv"); print(OUT)
