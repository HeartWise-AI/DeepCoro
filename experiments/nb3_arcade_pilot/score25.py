"""Score stage test50: per ARCADE category Dice (images where GT has it) for the 25-class prompt; and on the 13 shared segments,
25-class vs the 13-class pilot (out/E_segments) on the same 50 images. Writes out25/test50_score.json."""
import json, os, sys, numpy as np
from PIL import Image, ImageDraw
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from segments25 import PAL, CATS; from segments import SEGS
ARM = sys.argv[1] if len(sys.argv) > 1 else ""; D = "out25" + ("_" + ARM if ARM else "")
R = "/media/data1/datasets/DeepCoro_CLIP/arcade/syntax"; ann = json.load(open(f"{R}/test/annotations/test.json")); ims = sorted(ann["images"], key=lambda i: i["id"])[:50]
P25 = np.array([PAL[c] for c, _, _ in CATS]); P13 = np.array([c for _, c, _ in SEGS.values()]); NAME = {c: nm for c, nm, _ in CATS}
SEG13 = {nm: k + 1 for k, (n, (ids, _, _)) in enumerate(SEGS.items()) for nm in ids}
def dec(p, pal, thr=60):
    x = np.array(Image.open(p).convert("RGB").resize((512, 512), Image.NEAREST)).astype(int); d = np.linalg.norm(x[..., None, :] - pal[None, None], axis=-1)
    return np.where(d.min(-1) < thr, d.argmin(-1) + 1, 0)
def gt(img):
    m = Image.new("L", (512, 512), 0); dr = ImageDraw.Draw(m)
    for a in ann["annotations"]:
        if a["image_id"] == img["id"] and a["category_id"] <= 25:
            for p in a["segmentation"]: dr.polygon(list(map(float, p)), fill=a["category_id"])
    return np.array(m)
LADS, LCXS = {6, 7, 8, 9, 10, 11, 12}, {13, 14, 15, 16, 17, 18, 19, 24, 25}; sw = [0, 0]
per, s25, s13 = {c: [] for c, _, _ in CATS}, [], []
for im in ims:
    f = f"{H}/{D}/test/{im['file_name'][:-4]}_r0.png"
    if not os.path.exists(f): continue
    g = gt(im); p = dec(f, P25)  # index k+1 == CATS order; CATS order == category id 1..25
    gl, gc, pl, pc = np.isin(g, list(LADS)), np.isin(g, list(LCXS)), np.isin(p, list(LADS)), np.isin(p, list(LCXS))
    sw[0] += int((gl & pc).sum() + (gc & pl).sum()); sw[1] += int(((gl | gc) & (pl | pc)).sum())
    for c in per:
        if (g == c).any(): per[c].append(2 * ((p == c) & (g == c)).sum() / ((p == c).sum() + (g == c).sum()))
    f13 = f"{H}/out/E_segments/{im['file_name'][:-4]}_r0.png"
    if os.path.exists(f13):
        g13 = np.vectorize(lambda c: SEG13.get(NAME.get(c, ""), 0))(g); p25_13 = np.vectorize(lambda c: SEG13.get(NAME.get(c, ""), 0))(p); p13 = dec(f13, P13)
        for k in range(1, 14):
            if (g13 == k).any():
                s25.append((k, 2 * ((p25_13 == k) & (g13 == k)).sum() / ((p25_13 == k).sum() + (g13 == k).sum())))
                s13.append((k, 2 * ((p13 == k) & (g13 == k)).sum() / ((p13 == k).sum() + (g13 == k).sum())))
mac = lambda L: float(np.mean([np.mean([v for kk, v in L if kk == k]) for k in sorted({k for k, _ in L})]))
res = {"n_images": sum(os.path.exists(f"{H}/{D}/test/{i['file_name'][:-4]}_r0.png") for i in ims), "lad_lcx_swap_rate": round(sw[0] / max(sw[1], 1), 3), "per_category_dice": {NAME[c]: (round(float(np.mean(v)), 3), len(v)) for c, v in per.items() if v},
       "macro_25_on_present": round(float(np.mean([np.mean(v) for v in per.values() if v])), 3),
       "shared13_macro_25class_prompt": round(mac(s25), 3), "shared13_macro_13class_prompt": round(mac(s13), 3)}
json.dump(res, open(f"{H}/{D}/test50_score.json", "w"), indent=1); print(json.dumps(res, indent=1))
