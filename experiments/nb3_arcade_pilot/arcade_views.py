"""Coarse projection for ARCADE frames (ARCADE ships no angles/view). Derived from ARCADE expert annotation (oracle, mimics MHI where
the view comes from DICOM): system = right if only RCA-tree categories, left if only left-tree; for the left system, 'cranial' if the
LCx centroid is above the LAD centroid (LAD runs down to the apex), 'caudal' if the LAD centroid is above the LCx (> 20 px), else
no angulation; also 'cranial' when the LAD spans > 180 px vertically with no LCx below it (ARCADE often
annotates only the LAD in cranial frames; checked on a 16-frame overlay sheet 2026-12-13). Robert 2026-12-13: many NB3 errors are LAD / LCx inversions between cranial and caudal views. Writes arcade_views.csv."""
import csv, json, os, numpy as np
R = "/media/data1/datasets/DeepCoro_CLIP/arcade/syntax"; H = os.path.dirname(os.path.abspath(__file__))
RIGHT = {1, 2, 3, 4, 20, 21, 22, 23}; LAD = {6, 7, 8}; LCX = {13, 16}; MARGIN = 20; LAD_EXT = 180  # px of 512: LAD spanning > 35% of frame height
rows = []
for split in ("train", "test"):
    a = json.load(open(f"{R}/{split}/annotations/{split}.json")); by = {}
    for x in a["annotations"]:
        if x["category_id"] <= 25:
            pts = np.concatenate([np.array(p, float).reshape(-1, 2) for p in x["segmentation"]])
            by.setdefault(x["image_id"], []).append((x["category_id"], pts))
    for im in a["images"]:
        L = by.get(im["id"], []); cats = {c for c, _ in L}
        if not cats: view = ""
        elif cats <= RIGHT: view = "right coronary artery injection"
        elif not (cats & RIGHT):
            ylad = [p[:, 1].mean() for c, p in L if c in LAD]; ycx = [p[:, 1].mean() for c, p in L if c in LCX]
            lad = [p for c, p in L if c in LAD]; ext = (max(p[:, 1].max() for p in lad) - min(p[:, 1].min() for p in lad)) if lad else 0
            d = (np.mean(ycx) - np.mean(ylad)) if (ylad and ycx) else None
            if d is not None and d > MARGIN: ang = ", caudal angulation"
            elif lad and ext > LAD_EXT and (d is None or d < -MARGIN): ang = ", cranial angulation"  # LAD runs down to the apex
            else: ang = ""
            view = "left coronary artery injection" + ang
        else: view = ""
        rows.append({"split": split, "file_name": im["file_name"], "view": view})
with open(f"{H}/arcade_views.csv", "w", newline="") as f:
    w = csv.DictWriter(f, ["split", "file_name", "view"]); w.writeheader(); w.writerows(rows)
import collections; print(collections.Counter((r["split"], r["view"]) for r in rows))
