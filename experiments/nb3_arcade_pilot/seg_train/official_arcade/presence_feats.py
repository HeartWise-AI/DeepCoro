"""Step 2 features: per (image, class) statistics of the ensemble softmax, for a learned class-presence classifier.
Usage: python presence_feats.py DEVICE SPLIT ARM -> feats_{ARM}_{SPLIT}.npz (F: n x 26 x k features, names)."""
import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import sys, os, numpy as np, torch, cv2
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], sys.argv[3]]; DEV, SPLIT, ARM = sys.argv[1:4]
sys.argv = [sys.argv[0], DEV, SPLIT]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "score_official.py")).read()
exec(src[:src.index("def raw(")])  # same data, conditioning and model classes as score_official.py
PFX, COND = {"v4": ("mitb2_cond_mhiN_seed", True), "v2omfix": ("mitb2_26c_v2_seed", False)}[ARM]
ms = []
for sd in (0, 1, 2):
    m = Cond() if COND else smp.Unet("mit_b2", encoder_weights=None, in_channels=3, classes=26)
    m.load_state_dict(torch.load(f"{SEG}/{PFX}{sd}/best.pt", map_location="cpu")); ms.append(m.to(DEV).eval())
NAMES = ["log_area_largest", "log_area_total", "n_pieces", "max_prob", "mean_prob_largest", "mean_prob_class_px", "p99_prob", "argmax_present", "side_right"]
Fs = []
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    for i in range(0, len(X), 4):
        xb = torch.from_numpy(X[i:i + 4])[:, None].to(DEV); cb = torch.from_numpy(CT[i:i + 4]).to(DEV)
        lo = torch.stack([(m(xb, cb) if COND else m(xb.repeat(1, 3, 1, 1))).float() for m in ms]).mean(0)
        pr = torch.softmax(lo, 1).cpu().numpy(); am = pr.argmax(1)
        for b in range(len(pr)):
            f = np.zeros((26, len(NAMES)), np.float32)
            for c in range(1, 26):
                pc = pr[b, c]; msk = (am[b] == c).astype(np.uint8)
                cs, _ = cv2.findContours(msk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cs = [x for x in cs if len(x) >= 3]
                al = max((cv2.contourArea(x) for x in cs), default=0.0)
                if cs:
                    big = np.zeros_like(msk); cv2.drawContours(big, [max(cs, key=cv2.contourArea)], -1, 1, -1); mpl = float(pc[big > 0].mean()) if big.any() else 0.
                else: mpl = 0.
                f[c] = [np.log1p(al), np.log1p(msk.sum()), len(cs), pc.max(), mpl, float(pc[msk > 0].mean()) if msk.any() else 0., np.percentile(pc, 99), float(msk.any()), CT[i + b, 0]]
            Fs.append(f)
np.savez(f"{HERE}/feats_{ARM}_{SPLIT}.npz", F=np.stack(Fs), names=np.array(NAMES))
print(SPLIT, ARM, np.stack(Fs).shape)
