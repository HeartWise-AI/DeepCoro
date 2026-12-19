"""Score segmentation models with the official ARCADE syntax metric (Robert 2026-12-18: "re-score v4 with the official script").
Raw 26-class argmax (channel k = ARCADE category id k, 0 = background) of the same ensembles as eval_cond_ens.py, converted to one
COCO polygon per connected component (largest first, so the official 'first polygon per class' rule sees the largest piece), scored by
arcade_official_eval.py on the 300-image ARCADE test set, all 25 SYNTAX classes. Sanity arm: ground truth as prediction must give 1.0.
Usage: python official_arcade/score_official.py DEVICE"""
import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import json, os, sys, copy, numpy as np, pandas as pd, torch, cv2, segmentation_models_pytorch as smp
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); SEG = os.path.dirname(HERE); H = os.path.dirname(SEG); sys.path.insert(0, H); sys.path.insert(0, HERE)
from segments25 import allowed_cats
from arcade_official_eval import Arcade_phase_1_segmentation
R = "/media/data1/datasets/DeepCoro_CLIP/arcade/syntax"; DEV = sys.argv[1]; SPLIT = sys.argv[2] if len(sys.argv) > 2 else "test"
GTP = f"{R}/{SPLIT}/annotations/{SPLIT}.json"; ann = json.load(open(GTP)); IM = sorted(ann["images"], key=lambda i: i["id"])
X = np.stack([np.array(Image.open(f"{R}/{SPLIT}/images/{i['file_name']}").convert("L").resize((512, 512)), np.float32) / 255. for i in IM])
VIEWS = ['AP', 'AP Caudal', 'AP Cranial', 'LAO Caudal', 'LAO Cranial', 'LAO Lateral', 'LAO Straight', 'Other', 'RAO Caudal', 'RAO Cranial', 'RAO Lateral', 'RAO Straight']
ALLOW = np.zeros((2, 26), bool); ALLOW[0, [0] + allowed_cats("left")] = True; ALLOW[1, [0] + allowed_cats("right")] = True
AV = pd.read_csv(f"{H}/arcade_views_pred_jepa_all.csv").set_index(["split", "file_name"])
CT = np.array([[float(AV.loc[(SPLIT, i["file_name"])].side == "right"), VIEWS.index(AV.loc[(SPLIT, i["file_name"])].view_class),
                AV.loc[(SPLIT, i["file_name"])].primary_angle / 90, AV.loc[(SPLIT, i["file_name"])].secondary_angle / 90] for i in IM], np.float32)
class Cond(torch.nn.Module):  # identical to train_seg26_cond.py / eval_cond_ens.py
    def __init__(s):
        super().__init__(); s.u = smp.Unet("mit_b2", encoder_weights=None, in_channels=3, classes=26); s.emb = torch.nn.Embedding(len(VIEWS), 32)
        s.mlp = torch.nn.Sequential(torch.nn.Linear(32 + 3, 128), torch.nn.GELU()); ch = s.u.encoder.out_channels[-1]
        s.f_enc = torch.nn.Linear(128, 2 * ch); s.f_dec = torch.nn.Linear(128, 2 * 16); s.register_buffer("allow", torch.from_numpy(ALLOW))
    def forward(s, x, c):
        side = c[:, 0].long(); h = s.mlp(torch.cat([s.emb(c[:, 1].long()), c[:, :1], c[:, 2:]], 1))
        f = list(s.u.encoder(x.repeat(1, 3, 1, 1))); g, b = s.f_enc(h).chunk(2, 1); f[-1] = f[-1] * (1 + g[..., None, None]) + b[..., None, None]
        d = s.u.decoder(*f); g, b = s.f_dec(h).chunk(2, 1); d = d * (1 + g[..., None, None]) + b[..., None, None]
        lo = s.u.segmentation_head(d); return lo.float().masked_fill(~s.allow[side][..., None, None], -1e4)
def raw(prefix, seeds, cond, cache):
    if os.path.exists(cache): return np.load(cache)
    ms = []
    for sd in seeds:
        m = Cond() if cond else smp.Unet("mit_b2", encoder_weights=None, in_channels=3, classes=26)
        m.load_state_dict(torch.load(f"{SEG}/{prefix}{sd}/best.pt", map_location="cpu")); ms.append(m.to(DEV).eval())
    P = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(X), 8):
            xb = torch.from_numpy(X[i:i + 8])[:, None].to(DEV); cb = torch.from_numpy(CT[i:i + 8]).to(DEV)
            P.append(torch.stack([(m(xb, cb) if cond else m(xb.repeat(1, 3, 1, 1))).float() for m in ms]).mean(0).argmax(1).cpu().numpy())
    P = np.concatenate(P).astype(np.uint8); np.save(cache, P); return P
def to_coco(P, T=0):  # T: a class is submitted only if its largest connected piece has >= T pixels (post-processing; T chosen on val)
    out = {"images": ann["images"], "categories": ann["categories"], "annotations": []}; k = 0
    for img, p in zip(IM, P):
        for c in range(1, 26):
            cs, _ = cv2.findContours((p == c).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cs or max(cv2.contourArea(x) for x in cs) < T: continue
            for ct in sorted(cs, key=cv2.contourArea, reverse=True):
                if len(ct) < 3: continue
                k += 1; out["annotations"].append({"id": k, "image_id": img["id"], "category_id": c, "segmentation": [ct.reshape(-1).astype(float).tolist()],
                                                    "area": float(cv2.contourArea(ct)), "bbox": list(map(float, cv2.boundingRect(ct))), "iscrowd": 0})
    return out
def score(name, coco):
    pj = f"{HERE}/pred_{name}.json"; json.dump(coco, open(pj, "w"))
    r = Arcade_phase_1_segmentation(GTP, pj, f"{HERE}/metrics_{name}.json").evaluate()
    per = {}
    for inf in r["total info"]:
        for c, f in inf["f1_scores"].items(): per.setdefault(int(c), []).append(f)
    return r["total mean"], {ann["categories"][c - 1]["name"]: (float(np.mean(v)), len(v)) for c, v in sorted(per.items())}
GRID = [0, 25, 50, 100, 200, 400, 800, 1600, 3200]
ARMS = {"v4": ("mitb2_cond_mhiN_seed", True), "v2omfix": ("mitb2_26c_v2_seed", False)}
res = {"split": SPLIT, "sanity_gt": score(f"{SPLIT}_gt_sanity", copy.deepcopy(ann))[0], "arms": {}}
for a, (pfx, cond) in ARMS.items():
    P = raw(pfx, (0, 1, 2), cond, f"{HERE}/{a}_raw26_{SPLIT}.npy"); res["arms"][a] = {}
    for T in GRID:
        t, per = score(f"{SPLIT}_{a}_T{T}", to_coco(P, T)); res["arms"][a][T] = {"total": t, "per_class": per}
        print(f"{SPLIT} {a} T={T}: {t:.4f}", flush=True)
json.dump(res, open(f"{HERE}/official_scores_{SPLIT}.json", "w"), indent=1)
print("sanity", res["sanity_gt"])
