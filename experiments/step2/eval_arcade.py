"""Score the released DeepCoro ensemble against ARCADE SYNTAX masks (independent public reference)."""
import json, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd
from pycocotools import mask as cmask
from common import CLASS_NAMES, load_ensemble, segment_frames

split = sys.argv[1] if len(sys.argv) > 1 else "test"
out = Path(sys.argv[2] if len(sys.argv) > 2 else f"arcade_{split}")
out.mkdir(parents=True, exist_ok=True)
A = Path("/media/data1/datasets/DeepCoro_CLIP/arcade/syntax") / split
coco = json.load(open(A / "annotations" / f"{split}.json"))
anns = {}
for a in coco["annotations"]:
    anns.setdefault(a["image_id"], []).append(a)

device = sys.argv[5] if len(sys.argv) > 5 else "cuda:0"
if len(sys.argv) > 3:  # fine-tuned members: eval_arcade.py split out ckpt_dir members [device]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "step3"))
    from extract import load_members
    models = load_members([int(i) for i in sys.argv[4].split(",")], sys.argv[3], device)
else:
    models = load_ensemble(device)
inter = np.zeros(26); union = np.zeros(26); psum = np.zeros(26); gsum = np.zeros(26); rows = []
t0 = time.time()
for im in coco["images"]:
    img = cv2.imread(str(A / "images" / im["file_name"]), cv2.IMREAD_GRAYSCALE)
    gt = np.zeros(img.shape, np.uint8)
    for a in sorted(anns.get(im["id"], []), key=lambda a: -a["area"]):
        rle = cmask.frPyObjects(a["segmentation"], *img.shape)
        gt[cmask.decode(cmask.merge(rle)) > 0] = a["category_id"]
    probs, agree = segment_frames(models, img[None], device)
    pred = probs[0].float().argmax(0).numpy().astype(np.uint8)
    np.savez_compressed(out / f"{Path(im['file_name']).stem}.npz", pred=pred, gt=gt,
                        conf=(probs[0].float().max(0).values.numpy() * 255).astype(np.uint8),
                        agree=(agree[0].float().numpy() * 255).astype(np.uint8))
    r = {"image": im["file_name"]}
    for c in range(26):
        p, g = pred == c, gt == c
        inter[c] += (p & g).sum(); psum[c] += p.sum(); gsum[c] += g.sum()
        if g.any(): r[f"dice_{c}"] = 2 * (p & g).sum() / (p.sum() + g.sum())
    vp, vg = pred > 0, gt > 0
    r["dice_vessel"] = 2 * (vp & vg).sum() / max(vp.sum() + vg.sum(), 1)
    rows.append(r)
per_img = pd.DataFrame(rows); per_img.to_csv(out / "per_image.csv", index=False)
summary = pd.DataFrame({"class": range(26), "name": CLASS_NAMES, "gt_pixels": gsum, "pred_pixels": psum,
                        "dice_pooled": 2 * inter / np.maximum(psum + gsum, 1),
                        "dice_mean_img": [per_img.get(f"dice_{c}", pd.Series(dtype=float)).mean() for c in range(26)],
                        "n_img": [per_img.get(f"dice_{c}", pd.Series(dtype=float)).notna().sum() for c in range(26)]})
summary.to_csv(out / "summary.csv", index=False)
print(summary.round(3).to_string()); print("vessel dice", per_img.dice_vessel.mean(), "sec/img", (time.time() - t0) / len(rows))
