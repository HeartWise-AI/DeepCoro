"""Anatomy atlas for NB3 (Robert 2026-12-19: "views with human annotation of anatomy from all the views and coronaries as additional image").
3x3 grid from ARCADE TRAIN hand labels: left AP cranial, RAO cranial, LAO cranial, RAO caudal, LAO caudal, AP caudal; right LAO straight,
AP cranial, RAO straight. Per view: the train image with most labelled segments (predicted side/view = the JEPA classifier, same as the
prompts). Angiogram faded + segment colours (25-colour palette) + SYNTAX number at each segment's largest piece. Writes atlas.png (1080x1080)."""
import json, numpy as np, pandas as pd, cv2
from PIL import Image, ImageDraw, ImageFont
import sys; H = "/volume/DeepCoro/experiments/nb3_arcade_pilot"; sys.path.insert(0, H); from segments25 import PAL, CATS
R = "/media/data1/datasets/DeepCoro_CLIP/arcade/syntax"; TR = json.load(open(f"{R}/train/annotations/train.json")); NAME = {c: n for c, n, _ in CATS}
AV = pd.read_csv(f"{H}/arcade_views_pred_jepa_all.csv"); AV = AV[(AV.split == "train") & (AV.side == AV.gt_side)] if "gt_side" in AV else AV[AV.split == "train"]
A = pd.DataFrame(TR["annotations"]); A = A[A.category_id <= 25]; FN = {i["id"]: i["file_name"] for i in TR["images"]}; ID = {v: k for k, v in FN.items()}
NS = A.groupby("image_id").category_id.nunique()
PANELS = [("left", "AP Cranial"), ("left", "RAO Cranial"), ("left", "LAO Cranial"), ("left", "RAO Caudal"), ("left", "LAO Caudal"), ("left", "AP Caudal"),
          ("right", "LAO Straight"), ("right", "AP Cranial"), ("right", "RAO Straight")]
S = 360; out = Image.new("RGB", (3 * S, 3 * S), (0, 0, 0))
try: font = ImageFont.truetype("DejaVuSans-Bold.ttf", 15); tf = ImageFont.truetype("DejaVuSans-Bold.ttf", 16)
except OSError: font = tf = ImageFont.load_default()
for k, (side, view) in enumerate(PANELS):
    c = AV[(AV.side == side) & (AV.view_class == view)]; fn = max(c.file_name, key=lambda f: (NS.get(ID[f], 0), f))
    g = np.array(Image.open(f"{R}/train/images/{fn}").convert("L").resize((512, 512)), np.float32)
    lab = np.zeros((512, 512), np.uint8); m = Image.fromarray(lab); d = ImageDraw.Draw(m)
    for _, an in A[A.image_id == ID[fn]].iterrows():
        for p in an.segmentation: d.polygon(list(map(float, p)), fill=int(an.category_id))
    lab = np.array(m); rgb = np.stack([g * .45 + 40] * 3, -1)
    for cc in np.unique(lab)[1:]: rgb[lab == cc] = PAL[int(cc)]
    im = Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).resize((S, S)); dd = ImageDraw.Draw(im); sc = S / 512
    for cc in np.unique(lab)[1:]:
        n, _l, st, cen = cv2.connectedComponentsWithStats((lab == cc).astype(np.uint8)); j = 1 + int(np.argmax(st[1:, 4])); x, y = cen[j] * sc
        dd.text((x + 1, y + 1), NAME[int(cc)], fill=(0, 0, 0), font=font, anchor="mm"); dd.text((x, y), NAME[int(cc)], fill=(255, 255, 255), font=font, anchor="mm")
    dd.text((6, 6), f"{'LEFT' if side == 'left' else 'RIGHT'} coronary, {view}", fill=(255, 255, 0), font=tf)
    out.paste(im, ((k % 3) * S, (k // 3) * S))
out.save("atlas.png"); print("ok")
