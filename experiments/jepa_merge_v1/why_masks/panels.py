"""Blinded panels for the visual check: raw frame, human mask, masks X and Y (old / new in random order; key kept apart). Only the 70 anonymized MHI frames already approved for labelling, and 30 ARCADE validation images."""
import glob, json, os, sys, cv2, numpy as np, pandas as pd
S3 = "/volume/DeepCoro/experiments/step3"; P = "/volume/DeepCoro/experiments/nb3_arcade_pilot"; M3 = "/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3"; O = f"{S3}/merge_v1/why_masks"; os.makedirs(f"{O}/panels", exist_ok=True)
z = np.load(f"{S3}/mask_compare_20261228/data.npz"); ref, src, img = z["ref"], z["src"], z["image"]; A, N = [np.load(f"{S3}/mask_compare_20261228/pred_{f}.npy") for f in ("merged_A", "merged_A_new")]
NAMES = {"pRCA": [1], "mRCA": [2], "dRCA": [3], "PDA": [4, 19], "PL": [20, 21, 22, 23], "LM": [5], "pLAD": [6], "mLAD": [7], "dLAD": [8], "D1": [9, 10], "D2": [11, 12], "pLCx": [13], "dLCx": [16], "OM1": [15], "OM2": [24], "RI": [14], "LVP": [17, 18, 25]}
COL = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (255, 225, 25), (245, 130, 48), (255, 255, 255), (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 190), (0, 128, 128), (170, 110, 40), (255, 250, 200), (128, 0, 0), (170, 255, 195), (128, 128, 255)]
lut = np.zeros(256, int)
for i, c in enumerate(NAMES.values()): lut[c] = i + 1
s = pd.read_csv(f"{M3}/v4_teacher_v2/side_view.csv"); s = s[s.labelled].reset_index(drop=True); pos = {f: i for i, f in enumerate(s.frame_id)}; X = np.load(f"{M3}/private/raw512_labelled_order.npy", mmap_mode="r")
K = pd.read_csv(f"{P}/branch_annot/work/selection.csv").set_index("global_key"); fr = [K.loc[k].frame_id for k in K.index if glob.glob(f"{P}/branch_annot/work/export/{k}__*.npy")] + list(pd.read_csv(f"{P}/blind_read/work/side30.csv").frame_id[:30]); mh = np.flatnonzero(src != "arcade"); assert len(fr) == len(mh) == 70
R = 640
def draw(g, m, t):
    b = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR); L = cv2.resize(lut[m].astype(np.uint8), (R, R), interpolation=cv2.INTER_NEAREST); o = b.copy()
    for j in range(1, 18): o[L == j] = COL[j - 1][::-1]
    b = cv2.addWeighted(o, .45, b, .55, 0)
    for j, n in enumerate(NAMES, 1):
        k, _, st, ce = cv2.connectedComponentsWithStats((L == j).astype(np.uint8))
        for c in range(1, k):
            if st[c, 4] < 150: continue
            yy, xx = np.nonzero(_ == c); q = np.argmin((yy - ce[c][1]) ** 2 + (xx - ce[c][0]) ** 2); a = (int(min(xx[q] + 5, R - 60)), int(max(yy[q], 40)))
            cv2.putText(b, n, a, 0, .55, (0, 0, 0), 4, cv2.LINE_AA); cv2.putText(b, n, a, 0, .55, COL[j - 1][::-1], 1, cv2.LINE_AA)
    cv2.putText(b, t, (8, 26), 0, .8, (0, 0, 0), 5, cv2.LINE_AA); cv2.putText(b, t, (8, 26), 0, .8, (255, 255, 255), 2, cv2.LINE_AA); return b
rng = np.random.default_rng(29); ar = np.sort(rng.choice(np.flatnonzero(src == "arcade"), 30, replace=False)); items = [(int(i), "mhi") for i in mh] + [(int(i), "arcade") for i in ar]; key = []
for n, (i, w) in enumerate(items):
    u = np.array(X[pos[fr[list(mh).index(i)]]]) if w == "mhi" else (img[i] * 255).astype(np.uint8); d = np.abs(cv2.resize(u, (224, 224), interpolation=cv2.INTER_AREA).astype(float) / 255 - img[i]).mean(); assert d < .01, (n, d)
    g = cv2.resize(u, (R, R), interpolation=cv2.INTER_CUBIC); flip = bool(rng.random() < .5); a, b = (N, A) if flip else (A, N)
    cv2.imwrite(f"{O}/panels/{n:03d}.png", np.vstack([np.hstack([draw(g, np.zeros_like(ref[i]), "FRAME"), draw(g, ref[i], "HUMAN")]), np.hstack([draw(g, a[i], "X"), draw(g, b[i], "Y")])])); key.append(dict(panel=n, index=i, source=w, X="new" if flip else "old"))
json.dump(key, open(f"{O}/panel_key_do_not_open.json", "w")); print("panels", len(items))
