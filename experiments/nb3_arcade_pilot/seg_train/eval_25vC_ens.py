"""[arm C, 2026-12-14: NB3 v3 vessel-only] Ensemble of 3 seeds vs production frozen/v1, current best mitb2_26c ensemble and its OM-fix v2 ensemble. Base:
Ensemble of the 3 MiT-B2 26-class seeds (mean logits, argmax, as deepcoro perform_segmentation_inference) on ARCADE TEST;
paired image bootstrap vs the production ensemble frozen/v1 (macro over 13 segments, vessel Dice) + per segment."""
import json, os, sys, numpy as np, torch, segmentation_models_pytorch as smp
from PIL import Image, ImageDraw
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, H); from segments import SEGS
R = "/media/data1/datasets/DeepCoro_CLIP/arcade/syntax"; ann = json.load(open(f"{R}/test/annotations/test.json")); IM = sorted(ann["images"], key=lambda i: i["id"])
cat = {c["id"]: c["name"] for c in ann["categories"]}; ID2C = {s: k + 1 for k, (n, (ids, _, _)) in enumerate(SEGS.items()) for s in ids}
LUT = np.zeros(27, np.uint8)
for cid, nm in cat.items(): LUT[cid] = ID2C.get(nm, 0)
def gt(img):
    m = Image.new("L", (512, 512), 0); d = ImageDraw.Draw(m)
    for a in ann["annotations"]:
        if a["image_id"] == img["id"] and cat[a["category_id"]] != "stenosis":
            for p in a["segmentation"]: d.polygon(list(map(float, p)), fill=ID2C.get(cat[a["category_id"]], 255))
    return np.array(m)
G = np.stack([gt(i) for i in IM]); X = np.stack([np.array(Image.open(f"{R}/test/images/{i['file_name']}").convert("L").resize((512, 512)), np.float32) / 255. for i in IM])
DEV = sys.argv[1] if len(sys.argv) > 1 else "cuda:2"
def ens(prefix, cache):
    if os.path.exists(cache): return np.load(cache)
    ms = []
    for s in (0, 1, 2):
        m = smp.Unet("mit_b2", encoder_weights=None, in_channels=3, classes=26); m.load_state_dict(torch.load(f"{prefix}{s}/best.pt", map_location="cpu")); ms.append(m.to(DEV).eval())
    P = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(X), 8):
            xb = torch.from_numpy(X[i:i + 8])[:, None].to(DEV).repeat(1, 3, 1, 1)
            P.append(torch.stack([m(xb).float() for m in ms]).mean(0).argmax(1).cpu().numpy())
    P = LUT[np.concatenate(P)].astype(np.uint8); np.save(cache, P); return P
def per_img(P):
    D = np.full((len(P), 13), np.nan); V = np.zeros(len(P))
    for i, (p, y) in enumerate(zip(P, G)):
        for k in range(1, 14):
            if (y == k).any(): D[i, k - 1] = 2 * ((p == k) & (y == k)).sum() / ((p == k).sum() + (y == k).sum())
        yy = (y > 0) & (y != 255); V[i] = 2 * ((p > 0) & yy).sum() / ((p > 0).sum() + yy.sum())
    return D, V
E = per_img(ens("mitb2_25vC_seed", "mitb2_25vC_ensemble_test_pred.npy"))
REFS = {"production_frozen_v1": per_img(np.load("frozen_teacher_test_pred.npy")), "best_26c": per_img(np.load("mitb2_26c_ensemble_test_pred.npy")),
        "best_26c_v2_omfix": per_img(ens("mitb2_26c_v2_seed", "mitb2_26c_v2_ensemble_test_pred.npy"))}
rng = np.random.default_rng(0); B = [rng.integers(0, 300, 300) for _ in range(2000)]; a = np.arange(300)
mac = lambda D, j: np.nanmean(np.nanmean(D[j], 0))
res = {"armC_macro": round(mac(E[0], a), 4), "armC_vessel": round(E[1].mean(), 4)}
for k, F in REFS.items():
    dm = [mac(E[0], j) - mac(F[0], j) for j in B]; dv = [E[1][j].mean() - F[1][j].mean() for j in B]
    res[k] = dict(macro=round(mac(F[0], a), 4), vessel=round(F[1].mean(), 4),
                  delta_macro=[round(mac(E[0], a) - mac(F[0], a), 4), round(np.percentile(dm, 2.5), 4), round(np.percentile(dm, 97.5), 4)],
                  delta_vessel=[round(E[1].mean() - F[1].mean(), 4), round(np.percentile(dv, 2.5), 4), round(np.percentile(dv, 97.5), 4)])
res["per_segment_armC_best26c_v2"] = {n: [round(float(np.nanmean(E[0][:, k])), 3), round(float(np.nanmean(REFS["best_26c"][0][:, k])), 3), round(float(np.nanmean(REFS["best_26c_v2_omfix"][0][:, k])), 3)] for k, n in enumerate(SEGS)}
json.dump(res, open("mitb2_25vC_ensemble_vs_refs.json", "w"), indent=1); print(json.dumps(res, indent=1))
