"""Step 1 (Robert 2026-12-18 "try 1 then 2"): per-class presence cut-offs on the largest-piece area, tuned on ARCADE VAL only,
applied once to TEST. Fast scorer = exact re-implementation of the official logic (verified against arcade_official_eval.py):
image score = 0 if any submitted class is absent from the image's GT (official loop-order behaviour), else mean over GT classes of
F1(first-listed = largest predicted polygon, first GT polygon) with 0 for GT classes not submitted. Final test number from the official script."""
import json, sys, numpy as np, cv2
from arcade_official_eval import Arcade_phase_1_segmentation
R = "/media/data1/datasets/DeepCoro_CLIP/arcade/syntax"; H = __import__("os").path.dirname(__import__("os").path.abspath(__file__))
OFF = Arcade_phase_1_segmentation.__new__(Arcade_phase_1_segmentation)
def tables(split, arm):
    ann = json.load(open(f"{R}/{split}/annotations/{split}.json")); IM = sorted(ann["images"], key=lambda i: i["id"])
    P = np.load(f"{H}/{arm}_raw26_{split}.npy"); n = len(IM)
    G = np.zeros((n, 26), bool); gpoly = {}
    for a in ann["annotations"]:
        i = [k for k, im in enumerate(IM) if im["id"] == a["image_id"]][0]
        if a["category_id"] <= 25 and (i, a["category_id"]) not in gpoly: G[i, a["category_id"]] = True; gpoly[(i, a["category_id"])] = a["segmentation"][0]
    A = np.zeros((n, 26)); F = np.zeros((n, 26)); POLY = {}
    for i, p in enumerate(P):
        for c in range(1, 26):
            cs, _ = cv2.findContours((p == c).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cs = [x for x in cs if len(x) >= 3]
            if not cs: continue
            cs = sorted(cs, key=cv2.contourArea, reverse=True); A[i, c] = cv2.contourArea(cs[0]); POLY[(i, c)] = cs
            if G[i, c]: F[i, c] = OFF.calculate_f1_score(gpoly[(i, c)], cs[0].reshape(-1).astype(float).tolist())
    return ann, IM, G, A, F, POLY
def fast(G, A, F, T):
    S = A >= T[None, :]; S[:, 0] = False
    extra = (S & ~G).any(1); ng = G.sum(1)
    sc = np.where(extra | (ng == 0), 0.0, (np.where(S & G, F, 0)).sum(1) / np.maximum(ng, 1))
    return float(sc.mean())
def coco(ann, IM, POLY, T):
    out = {"images": ann["images"], "categories": ann["categories"], "annotations": []}; k = 0
    for (i, c), cs in sorted(POLY.items()):
        if cv2.contourArea(cs[0]) < T[c]: continue
        for ct in cs:
            k += 1; out["annotations"].append({"id": k, "image_id": IM[i]["id"], "category_id": c, "segmentation": [ct.reshape(-1).astype(float).tolist()], "iscrowd": 0})
    return out
def official(split, ann, IM, POLY, T, tag):
    pj = f"{H}/pred_{tag}.json"; json.dump(coco(ann, IM, POLY, T), open(pj, "w"))
    return Arcade_phase_1_segmentation(f"{R}/{split}/annotations/{split}.json", pj, f"{H}/metrics_{tag}.json").evaluate()["total mean"]
if __name__ == "__main__":
  GRID = [0, 50, 100, 200, 300, 400, 600, 800, 1000, 1300, 1600, 2000, 2500, 3200, 4000, 6000, 1e9]
  out = {}
  for arm in ("v4", "v2omfix"):
      v = tables("val", arm); t = tables("test", arm)
      T800 = np.full(26, 800.0)
      chk = (fast(v[2], v[3], v[4], T800), official("val", v[0], v[1], v[5], T800, f"chk_val_{arm}"))
      T = T800.copy(); best = fast(v[2], v[3], v[4], T)
      for rnd in range(4):  # coordinate descent on VAL
          for c in range(1, 26):
              for g in GRID:
                  T2 = T.copy(); T2[c] = g; s = fast(v[2], v[3], v[4], T2)
                  if s > best + 1e-9: best, T = s, T2
      test_fast = fast(t[2], t[3], t[4], T); test_off = official("test", t[0], t[1], t[5], T, f"perclass_test_{arm}")
      out[arm] = {"check_val_T800_fast_vs_official": chk, "val_tuned": best, "thresholds": {str(c): (None if T[c] >= 1e9 else T[c]) for c in range(1, 26)},
                  "test_official": test_off, "test_fast": test_fast, "test_global_T800_official_ref": None}
      print(arm, "check fast/official val T800:", [round(x, 4) for x in chk], "| val tuned", round(best, 4), "| TEST official", round(test_off, 4), "(fast", round(test_fast, 4), ")", flush=True)
      print("  never submitted:", [ann_c["name"] for ann_c in v[0]["categories"][:25] if T[ann_c["id"]] >= 1e9])
  json.dump(out, open(f"{H}/perclass_results.json", "w"), indent=1)
