import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import sys, numpy as np, pandas as pd, torch, segmentation_models_pytorch as smp
from PIL import Image
sys.path.insert(0, "/volume/DeepCoro/experiments/nb3_arcade_pilot"); from segments25 import allowed_cats
SEG = "/volume/DeepCoro/experiments/nb3_arcade_pilot/seg_train"; S = "/volume/DeepCoro/experiments/nb3_arcade_pilot/blind_read/work"; D = "/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3"
VIEWS = ['AP', 'AP Caudal', 'AP Cranial', 'LAO Caudal', 'LAO Cranial', 'LAO Lateral', 'LAO Straight', 'Other', 'RAO Caudal', 'RAO Cranial', 'RAO Lateral', 'RAO Straight']
ALLOW = np.zeros((2, 26), bool); ALLOW[0, [0] + allowed_cats("left")] = True; ALLOW[1, [0] + allowed_cats("right")] = True
src = open(f"{SEG}/official_arcade/score_official.py").read(); i = src.index("class Cond"); j = src.index("def raw(")
exec(src[i:j])
sd = pd.read_csv(f"{S}/side30.csv"); sd = sd[sd.side.isin(["left", "right"])].reset_index(drop=True)
X = np.stack([np.array(Image.open(f"{D}/frames/{f}.png").convert("L").resize((512, 512)), np.float32) / 255. for f in sd.frame_id])
pv = [v if v in VIEWS else "Other" for v in sd.pred_view]
CT = np.array([[float(s == "right"), VIEWS.index(v), a / 90, b / 90] for s, v, a, b in zip(sd.side, pv, sd.primary_angle.fillna(0), sd.secondary_angle.fillna(0))], np.float32)
ms = []
for k in (0, 1, 2):
    m = Cond(); m.load_state_dict(torch.load(f"{SEG}/mitb2_cond_mhiN_seed{k}/best.pt", map_location="cpu")); ms.append(m.to("cuda").eval())
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    P = torch.stack([m(torch.from_numpy(X)[:, None].cuda(), torch.from_numpy(CT).cuda()).float() for m in ms]).mean(0).argmax(1).cpu().numpy().astype(np.uint8)
np.save(f"{S}/v4_30.npy", P); print(P.shape)
