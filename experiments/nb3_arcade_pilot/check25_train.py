"""Check the new 25-class view-aware NB3 ARCADE TRAIN labels (out25_view/train) against ARCADE train ground truth.
Per-category Dice (images where GT has the category), LAD<->LCx swap rate, run r0 vs r1 agreement (25-class pixel agreement on
pixels either run labels), and on the 13 shared segments vs the old 13-class labels (out_train/E_segments, same images, r0).
Image-level bootstrap (1,000) 95% CI for macro Dice. Writes out25_view/train_check.json. Usage: check25_train.py"""
import json, os, sys, numpy as np
from PIL import Image, ImageDraw
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from segments25 import PAL, CATS; from segments import SEGS
R = "/media/data1/datasets/DeepCoro_CLIP/arcade/syntax/train"; ann = json.load(open(f"{R}/annotations/train.json"))
P25 = np.array([PAL[c] for c, _, _ in CATS]); P13 = np.array([c for _, c, _ in SEGS.values()]); NAME = {c: nm for c, nm, _ in CATS}
SEG13 = {nm: k + 1 for k, (n, (ids, _, _)) in enumerate(SEGS.items()) for nm in ids}
L13 = np.zeros(26, int)
for c in range(1, 26): L13[c] = SEG13.get(NAME[c], 0)
LADS, LCXS = [6, 7, 8, 9, 10, 11, 12], [13, 14, 15, 16, 17, 18, 19, 24, 25]
by = {}
for a in ann["annotations"]:
    if a["category_id"] <= 25: by.setdefault(a["image_id"], []).append(a)
def dec(p, pal, thr=60):
    x = np.array(Image.open(p).convert("RGB").resize((512, 512), Image.NEAREST)).astype(int); d = np.linalg.norm(x[..., None, :] - pal[None, None], axis=-1)
    return np.where(d.min(-1) < thr, d.argmin(-1) + 1, 0)
def gt(img):
    m = Image.new("L", (512, 512), 0); dr = ImageDraw.Draw(m)
    for a in by.get(img["id"], []):
        for p in a["segmentation"]: dr.polygon(list(map(float, p)), fill=a["category_id"])
    return np.array(m)
dice = lambda p, g: 2 * (p & g).sum() / (p.sum() + g.sum())
rows = []  # per image: {cat: dice}, swap counts, agreement, 13-class pairs
for im in sorted(ann["images"], key=lambda i: i["id"]):
    s = im["file_name"][:-4]; f0, f1 = f"{H}/out25_view/train/{s}_r0.png", f"{H}/out25_view/train/{s}_r1.png"
    if not os.path.exists(f0): continue
    g = gt(im); p = dec(f0, P25); r = {"d": {}, "d13_new": {}, "d13_old": {}}
    for c in range(1, 26):
        if (g == c).any(): r["d"][c] = dice(p == c, g == c)
    gl, gc, pl, pc = np.isin(g, LADS), np.isin(g, LCXS), np.isin(p, LADS), np.isin(p, LCXS)
    r["sw"] = (int((gl & pc).sum() + (gc & pl).sum()), int(((gl | gc) & (pl | pc)).sum()))
    if os.path.exists(f1):
        q = dec(f1, P25); u = (p > 0) | (q > 0); r["agree"] = float((p == q)[u].mean()) if u.any() else None
    fo = f"{H}/out_train/E_segments/{s}_r0.png"
    if os.path.exists(fo):
        g13, n13, o13 = L13[g], L13[p], dec(fo, P13)
        for k in range(1, 14):
            if (g13 == k).any(): r["d13_new"][k] = dice(n13 == k, g13 == k); r["d13_old"][k] = dice(o13 == k, g13 == k)
    rows.append(r)
def macro(rs, key):
    ks = sorted({k for r in rs for k in r[key]}); return float(np.mean([np.mean([r[key][k] for r in rs if k in r[key]]) for k in ks]))
rng = np.random.default_rng(0); B = lambda key: [round(float(x), 3) for x in np.percentile([macro([rows[i] for i in rng.integers(0, len(rows), len(rows))], key) for _ in range(1000)], [2.5, 97.5])]
pc = {NAME[c]: (round(float(np.mean([r["d"][c] for r in rows if c in r["d"]])), 3), sum(c in r["d"] for r in rows)) for c in range(1, 26) if any(c in r["d"] for r in rows)}
both = [r for r in rows if r["d13_new"]]
diff = [macro([both[i] for i in idx], "d13_new") - macro([both[i] for i in idx], "d13_old") for idx in (rng.integers(0, len(both), len(both)) for _ in range(1000))] if both else [0]
ag = [r["agree"] for r in rows if r.get("agree") is not None]
res = {"n_images": len(rows), "n_with_both_runs": len(ag), "macro25_dice": round(macro(rows, "d"), 3), "macro25_ci": B("d"),
       "lad_lcx_swap_rate": round(sum(r["sw"][0] for r in rows) / max(sum(r["sw"][1] for r in rows), 1), 3),
       "run_agreement_mean": round(float(np.mean(ag)), 3) if ag else None,
       "shared13_new_25class_view": round(macro(both, "d13_new"), 3) if both else None, "shared13_old_13class": round(macro(both, "d13_old"), 3) if both else None,
       "shared13_diff_ci": [round(float(x), 3) for x in np.percentile(diff, [2.5, 97.5])], "per_category_dice_n": pc}
json.dump(res, open(f"{H}/out25_view/train_check.json", "w"), indent=1); print(json.dumps(res, indent=1))
