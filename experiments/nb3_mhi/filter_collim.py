"""Collimation / faint-frame metrics for NB3 candidate frames (Robert 2026-12-19 agreed: drop heavily collimated or very faint frames).
border_flat / inner_flat = flat share in the border band (4-20% from each edge) / in the centre; collimation = border much flatter than centre.\nflat_frac = share of the unmasked image area that is flat (local 15x15 std < 3 grey levels): a collimator shutter / blurred box is flat.
dark_vessel = 99th percentile of (local mean - pixel) on a 31x31 window: contrast of the darkest thin structures (dye).
Writes D/collim.csv. Thresholds are set by looking at the distribution and the flagged frames (stated in HANDOFF), not tuned on NB3 output."""
import sys, glob, os, numpy as np, pandas as pd, cv2
from multiprocessing import Pool
D = sys.argv[1]
M = np.ones((512, 512), bool); b = int(0.04 * 512); M[:b] = M[-b:] = False; M[:, :b] = M[:, -b:] = False
ch, cw = int(0.12 * 512), int(0.22 * 512)
for ys in (slice(0, ch), slice(512 - ch, 512)):
    for xs in (slice(0, cw), slice(512 - cw, 512)): M[ys, xs] = False
B = np.zeros((512, 512), bool); lo, hi = int(.04 * 512), int(.20 * 512)
B[lo:hi] = B[512 - hi:512 - lo] = True; B[:, lo:hi] = B[:, 512 - hi:512 - lo] = True; B &= M
I = M.copy(); I[:hi] = I[512 - hi:] = False; I[:, :hi] = I[:, 512 - hi:] = False
def f(p):
    g = cv2.imread(p, cv2.IMREAD_GRAYSCALE).astype(np.float32)
    mu = cv2.blur(g, (15, 15)); sd = np.sqrt(np.maximum(cv2.blur(g * g, (15, 15)) - mu * mu, 0))
    flat = float(((sd < 3) & M).sum() / M.sum()); dv = float(np.percentile((cv2.blur(g, (31, 31)) - g)[M], 99))
    fb = float(((sd < 3) & B).sum() / B.sum()); fi = float(((sd < 3) & I).sum() / I.sum())
    return dict(frame_id=os.path.basename(p)[:-4], flat_frac=round(flat, 4), dark_vessel=round(dv, 2), border_flat=round(fb, 4), inner_flat=round(fi, 4), border_minus_inner=round(fb - fi, 4))
if __name__ == "__main__":
    with Pool(16) as pool: R = pd.DataFrame(pool.map(f, sorted(glob.glob(f"{D}/frames/*.png")), chunksize=16))
    R.to_csv(f"{D}/collim.csv", index=False); print(R.describe().round(3).to_string())
