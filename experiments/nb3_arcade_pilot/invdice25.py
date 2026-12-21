"""'Inverse' scoring of NB3 25-class labels (Robert 2026-12-13: "inverse dice ARCADE on Nano Banana"). Dice is symmetric, so the
informative inverse is to score only where ARCADE drew something, which removes the penalty for real vessels ARCADE leaves unlabelled:
- coverage: share of ARCADE-labelled pixels that NB3 labels as any vessel;
- naming accuracy: among ARCADE-labelled pixels that NB3 also labels, share given the SAME category (25-class), and on the 13 shared segments;
- per-category recall |NB3_c & ARCADE_c| / |ARCADE_c| (images where ARCADE has c) and macro recall;
- for contrast, NB3 precision inside the ARCADE vessel area only (|NB3_c & ARCADE_c| / |NB3_c & ARCADE_any|).
Sets: train r0 (998, view arm); test50 plain / rules / view. Image bootstrap 95% CI (1,000) on macro recall and naming accuracy.
Usage: invdice25.py -> out25_view/invdice.json"""
import json, os, sys, numpy as np
from PIL import Image, ImageDraw
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from segments25 import PAL, CATS; from segments import SEGS
R = "/media/data1/datasets/DeepCoro_CLIP/arcade/syntax"; P25 = np.array([PAL[c] for c, _, _ in CATS]); NAME = {c: n for c, n, _ in CATS}
SEG13 = {nm: k + 1 for k, (n, (ids, _, _)) in enumerate(SEGS.items()) for nm in ids}; L13 = np.array([0] + [SEG13.get(NAME[c], 0) for c in range(1, 26)])
def dec(p):
    x = np.array(Image.open(p).convert("RGB").resize((512, 512), Image.NEAREST)).astype(int); d = np.linalg.norm(x[..., None, :] - P25[None, None], axis=-1)
    return np.where(d.min(-1) < 60, d.argmin(-1) + 1, 0)
def score(split, outdir, n=None):
    ann = json.load(open(f"{R}/{split}/annotations/{split}.json")); by = {}
    for a in ann["annotations"]:
        if a["category_id"] <= 25: by.setdefault(a["image_id"], []).append(a)
    ims = sorted(ann["images"], key=lambda i: i["id"]); ims = ims[:n] if n else ims[2:] if split == "train" else ims
    rows = []
    for im in ims:
        f = f"{H}/{outdir}/{im['file_name'][:-4]}_r0.png"
        if not os.path.exists(f): continue
        m = Image.new("L", (512, 512), 0); dr = ImageDraw.Draw(m)
        for a in by.get(im["id"], []):
            for p in a["segmentation"]: dr.polygon(list(map(float, p)), fill=a["category_id"])
        g = np.array(m); p = dec(f); G, both = g > 0, (g > 0) & (p > 0)
        r = {"cov": (both.sum(), G.sum()), "name25": ((p == g)[both].sum(), both.sum()), "name13": ((L13[p] == L13[g])[both & (L13[g] > 0)].sum(), (both & (L13[g] > 0)).sum()), "rec": {}, "prec_in": {}}
        for c in range(1, 26):
            if (g == c).any(): r["rec"][c] = ((p == c) & (g == c)).sum() / (g == c).sum()
            pc = (p == c) & G
            if pc.any(): r["prec_in"][c] = ((p == c) & (g == c)).sum() / pc.sum()
        rows.append(r)
    ratio = lambda rs, k: float(sum(r[k][0] for r in rs) / max(sum(r[k][1] for r in rs), 1))
    def macro(rs, k):
        cs = sorted({c for r in rs for c in r[k]}); return float(np.mean([np.mean([r[k][c] for r in rs if c in r[k]]) for c in cs]))
    rng = np.random.default_rng(0); bs = [[rows[i] for i in rng.integers(0, len(rows), len(rows))] for _ in range(1000)]
    ci = lambda fn: [round(float(x), 3) for x in np.percentile([fn(b) for b in bs], [2.5, 97.5])]
    per = {NAME[c]: (round(float(np.mean([r["rec"][c] for r in rows if c in r["rec"]])), 3), sum(c in r["rec"] for r in rows)) for c in range(1, 26) if any(c in r["rec"] for r in rows)}
    return {"n_images": len(rows), "coverage_of_arcade": round(ratio(rows, "cov"), 3), "naming_acc_25": round(ratio(rows, "name25"), 3), "naming_acc_25_ci": ci(lambda b: ratio(b, "name25")),
            "naming_acc_shared13": round(ratio(rows, "name13"), 3), "macro_recall_25": round(macro(rows, "rec"), 3), "macro_recall_25_ci": ci(lambda b: macro(b, "rec")),
            "macro_precision_inside_arcade": round(macro(rows, "prec_in"), 3), "per_category_recall_n": per}
if len(sys.argv) > 1:  # extra test50 arms only, e.g. predclip predjepa (2026-12-14)
    res = {f"test50_{a}": score("test", f"out25_{a}/test", 50) for a in sys.argv[1:]}; json.dump(res, open(f"{H}/out25_view/invdice_{'_'.join(sys.argv[1:])}.json", "w"), indent=1)
    for k, v in res.items(): print(k, {a: b for a, b in v.items() if a != "per_category_recall_n"})
    sys.exit()
res = {"train_view_r0": score("train", "out25_view/train"), "test50_plain": score("test", "out25/test", 50),
       "test50_rules": score("test", "out25_rules/test", 50), "test50_view": score("test", "out25_view/test", 50)}
json.dump(res, open(f"{H}/out25_view/invdice.json", "w"), indent=1)
for k, v in res.items(): print(k, {a: b for a, b in v.items() if a != "per_category_recall_n"})
