"""Mask-conditioned NB3 pilot (Robert 2026-12-19: "Can we condition them on previous masks? In addition to prompt").
50 ARCADE TEST images (first 50 by id, as test50). Both arms: prompt_side(predicted side, dominance unknown, predicted view+angles from
the JEPA view classifier) = the final MHI prompt. Arm P: frame only. Arm M: frame + the v4 3-seed ensemble mask (view/side conditioned,
argmax of 26 classes, official_arcade/v4_raw26_test.npy; v4 never trained on ARCADE test) painted with the same 25-colour palette, plus a
guide sentence. One run per image. Decode = ridge decode of clean_mhi_v4 (FLOOR 64) + side rule. Score: per-class Dice vs ARCADE hand labels
(25 classes, images where GT has the class), v4 itself as a free reference. Pre-set rule (written before any call): adopt M for the MHI run if
mean branch Dice (D1 9, D2 10, 12a, 12b, 13 dLCx, 14, 16, 4 PDA, 16a-c) M - P > 0 with paired image bootstrap 95% CI > 0, and all-class macro
M - P >= -.01. Usage: pilot_maskcond.py run|score
[Amendment 2026-12-19, Robert "maybe condition it with arcade" (before any pilot result was seen): arms A = frame + one ARCADE TRAIN worked
example (angiogram + its hand-label map, same predicted side and view, the train image with most labelled segments; fixed per side/view),
MA = frame + v4 draft + the same example. Same scoring. Choice among M, A, MA: the arm meeting the rule above (vs P) with the highest branch
Dice; with 3 arms on 50 images the winner's gain is optimistic, the full MHI run is then checked at gate A as before.]
[Amendment 2, 2026-12-19, Robert "views with human annotation of anatomy from all the views and coronaries as additional image" (before
results): arms X = frame + atlas (maskcond/atlas.png, build_atlas.py: 9 ARCADE-train hand-labelled views, segment numbers written), MX = frame
+ v4 draft + atlas. Choice now among M, A, MA, X, MX with the same rule; 5 arms -> winner optimistic.]"""
import base64, json, os, sys, time, concurrent.futures as cf, io, requests, numpy as np, pandas as pd
from PIL import Image, ImageDraw
H = "/volume/DeepCoro/experiments/nb3_arcade_pilot"; sys.path.insert(0, H); from segments25 import PAL, CATS, prompt_side, allowed_cats
SPLIT = os.environ.get("SPLIT", "test"); NI = int(os.environ.get("N", "50"))
OUT = f"{H}/maskcond" + ("" if SPLIT == "test" else f"/{SPLIT}"); R = "/media/data1/datasets/DeepCoro_CLIP/arcade/syntax"
ann = json.load(open(f"{R}/{SPLIT}/annotations/{SPLIT}.json")); IM = sorted(ann["images"], key=lambda i: i["id"]); IDX = list(range(NI)); ims = IM[:NI]
AV = pd.read_csv(f"{H}/arcade_views_pred_jepa_all.csv").set_index(["split", "file_name"])
V4 = np.load(f"{H}/seg_train/official_arcade/v4_raw26_{SPLIT}.npy")  # order = sorted by id, same as IM
KEY = open(os.path.expanduser("~/.nanobanana3_key")).read().strip()
URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-nano-banana-3:generateContent"
GUIDE = (" A SECOND image is attached: a draft segmentation of this same frame made by another model, in exactly the same colour code. "
         "Use it as a guide for vessel position and segment names, but the angiogram (first image) is the truth: correct names and shapes "
         "where the angiogram disagrees, add visible segments the draft missed, and remove anything not visible as a contrast-filled vessel "
         "in the angiogram (including catheters). Output only the corrected map for the first image.")
TR = json.load(open(f"{R}/train/annotations/train.json")); TRI = {i["id"]: i for i in TR["images"]}
AVt = pd.read_csv(f"{H}/arcade_views_pred_jepa_all.csv"); AVt = AVt[AVt.split == "train"]
NSEG = pd.Series({TRI[k]["file_name"]: v for k, v in pd.DataFrame(TR["annotations"]).query("category_id <= 25").groupby("image_id").category_id.nunique().items()})
def ref_for(side, view):
    c = AVt[(AVt.side == side) & (AVt.view_class == (view or "Other"))]
    if len(c) == 0: c = AVt[AVt.side == side]
    fn = max(c.file_name, key=lambda f: (NSEG.get(f, 0), f)); img = next(i for i in TR["images"] if i["file_name"] == fn)
    a = np.array(Image.open(f"{R}/train/images/{fn}").convert("L").resize((512, 512)))
    m = Image.new("RGB", (512, 512), (0, 0, 0)); d = ImageDraw.Draw(m)
    for an in TR["annotations"]:
        if an["image_id"] == img["id"] and an["category_id"] <= 25:
            for p in an["segmentation"]: d.polygon(list(map(float, p)), fill=PAL[an["category_id"]])
    return a, np.array(m)
REFT = (" Two more images follow: a worked example from ANOTHER patient with the same injection side and a similar projection - an angiogram "
        "and its expert segmentation in exactly this colour code. Follow the same naming conventions and drawing style. Output only the map for the first image.")
ATLAS = np.array(Image.open(f"{H}/maskcond/atlas.png").convert("RGB"))
ATT = (" The LAST image is an anatomy atlas, not the frame to segment: hand-annotated left and right coronary angiograms in standard "
       "projections (projection written on each panel), every segment painted in exactly this colour code with its SYNTAX number. Use it to "
       "name the segments of the first image for its projection. Output only the map for the first image.")
def info(i):
    r = AV.loc[(SPLIT, ims[i]["file_name"])]; view = None if r.view_class == "Other" else r.view_class
    return r.side, view, (float(r.primary_angle), float(r.secondary_angle))
def png(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, format="PNG"); return base64.b64encode(b.getvalue()).decode()
def maskimg(i):
    m = V4[i]; x = np.zeros((512, 512, 3), np.uint8)
    for c in range(1, 26): x[m == c] = PAL[c]
    return x
def call(a):
    arm, i = a; stem = f"{OUT}/{arm}/{i:03d}"
    if os.path.exists(stem + ".png"): return
    side, view, ang = info(i); txt = prompt_side(side, "unknown", view, ang) + (GUIDE if "M" in arm else "") + (REFT if "A" in arm else "") + (ATT if "X" in arm else "")
    im = np.array(Image.open(f"{R}/{SPLIT}/images/{ims[i]['file_name']}").convert("L").resize((512, 512)))
    parts = [{"text": txt}, {"inline_data": {"mime_type": "image/png", "data": png(im)}}]
    if "M" in arm: parts.append({"inline_data": {"mime_type": "image/png", "data": png(maskimg(i))}})
    if "A" in arm:
        ra, rm = ref_for(side, view); parts += [{"inline_data": {"mime_type": "image/png", "data": png(ra)}}, {"inline_data": {"mime_type": "image/png", "data": png(rm)}}]
    if "X" in arm: parts.append({"inline_data": {"mime_type": "image/png", "data": png(ATLAS)}})
    body = {"contents": [{"parts": parts}], "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]}}
    for t in range(4):
        try:
            q = requests.post(URL, headers={"x-goog-api-key": KEY}, json=body, timeout=300)
            if q.status_code == 200: break
            if q.status_code == 403: print("BILLING_403", flush=True); os._exit(3)
            time.sleep(20 * (t + 1))
        except requests.RequestException: time.sleep(20)
    else: json.dump({"http": "failed"}, open(stem + ".json", "w")); return
    j = q.json(); meta = {"usage": j.get("usageMetadata"), "image": False}
    for p in j.get("candidates", [{}])[0].get("content", {}).get("parts", []):
        d = p.get("inlineData") or p.get("inline_data")
        if d: open(stem + ".png", "wb").write(base64.b64decode(d["data"])); meta["image"] = True
    json.dump(meta, open(stem + ".json", "w"))
def decoder():
    src = open(f"{H}/clean_mhi_v4.py").read(); src = src[:src.index("def rim(")]
    src = (src.replace("os.path.dirname(os.path.abspath(__file__))", repr(H)).replace("MODE, FLOOR = sys.argv[1], int(sys.argv[2])", "MODE, FLOOR = 'stats', 64")
              .replace('S = pd.read_csv(f"{V2}/mhi_side_dominance.csv"); S = S[S.side.isin(["left", "right"])]', ""))
    g = {}; exec(src, g); return g["ridge_decode"]
def gt(i):
    m = Image.new("L", (512, 512), 0); d = ImageDraw.Draw(m)
    for a in ann["annotations"]:
        if a["image_id"] == ims[i]["id"] and a["category_id"] <= 25:
            for p in a["segmentation"]: d.polygon(list(map(float, p)), fill=a["category_id"])
    return np.array(m)
if __name__ == "__main__":
    if sys.argv[1] == "run":
        ARMS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["P", "M"]
        for a in ARMS: os.makedirs(f"{OUT}/{a}", exist_ok=True)
        with cf.ThreadPoolExecutor(6) as ex: list(ex.map(call, [(a, i) for i in IDX for a in ARMS]))
        print("calls done", sum(os.path.exists(f"{OUT}/{a}/{i:03d}.png") for a in ARMS for i in IDX))
    else:
        rd = decoder(); BR = [9, 10, 15, 24, 16, 17, 20, 4, 21, 22, 23]; NAME = {c: n for c, n, _ in CATS}
        AR = [a for a in ("P", "M", "A", "MA", "X", "MX") if os.path.isdir(f"{OUT}/{a}")]; D = {a: np.full((NI, 26), np.nan) for a in AR + ["v4"]}
        for i in IDX:
            G = gt(i); side = info(i)[0]
            preds = {"v4": V4[i].astype(int)}
            for a in AR:
                f = f"{OUT}/{a}/{i:03d}.png"
                if not os.path.exists(f): preds[a] = None; continue
                lab, _ = rd(np.array(Image.open(f).convert("RGB").resize((512, 512), Image.NEAREST)).astype(np.int64))
                if side in ("left", "right"): lab[(lab > 0) & (lab != 255) & ~np.isin(lab, allowed_cats(side))] = 255
                preds[a] = lab.astype(int)
            for c in range(1, 26):
                g = G == c
                if not g.any(): continue
                for a, p in preds.items():
                    if p is None: continue
                    q = p == c; D[a][i, c] = 2 * (g & q).sum() / (g.sum() + q.sum())
        rng = np.random.default_rng(0); res = {}
        def summ(X, cols): return np.nanmean(np.nanmean(X[:, cols], 0))
        allc = list(range(1, 26))
        for a in D: res[a] = {"macro_all": float(summ(D[a], allc)), "macro_branch": float(summ(D[a], BR)),
                             "per_class": {NAME[c]: (None if np.isnan(D[a][:, c]).all() else round(float(np.nanmean(D[a][:, c])), 3)) for c in allc}}
        REF = "P" if "P" in AR else "v4"
        for arm in [a for a in AR + ["v4"] if a != REF]:
          for nm, cols in (("branch", BR), ("all", allc)):
            bs = []
            for _ in range(2000):
                s = rng.integers(0, NI, NI); bs.append(summ(D[arm][s], cols) - summ(D[REF][s], cols))
            res[f"{arm}_minus_{REF}_{nm}"] = [float(summ(D[arm], cols) - summ(D[REF], cols)), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]
        json.dump(res, open(f"{OUT}/pilot_score.json", "w"), indent=1)
        for a in D: print(a, "macro all %.3f branch %.3f" % (res[a]["macro_all"], res[a]["macro_branch"]))
        for arm in [a for a in AR + ["v4"] if a != REF]: print(arm, "-", REF, "branch", [round(x, 3) for x in res[f"{arm}_minus_{REF}_branch"]], "all", [round(x, 3) for x in res[f"{arm}_minus_{REF}_all"]])
        print("class", AR + ["v4"])
        for c in NAME.values(): print(c, [res[a]["per_class"][c] for a in AR + ["v4"]])
