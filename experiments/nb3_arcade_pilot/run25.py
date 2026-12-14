"""Uniform 25-class NB3 labels (segments25.py). Stage 'test50': 50 ARCADE TEST images x1 run, scored vs ARCADE per category and vs the
13-class arm E on the same images. Stage 'train': 998 ARCADE TRAIN images (few-shot examples excluded) x2 runs. Resumable, $ cap.
Usage: run25.py test50|test50_rules|test50_view|train|train_view CAP_DOLLARS"""
import base64, json, os, sys, time, threading, concurrent.futures as cf, requests, numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from segments25 import PROMPT, PAL, VIEW_RULES, prompt_for; import csv
R = "/media/data1/datasets/DeepCoro_CLIP/arcade/syntax"; H = os.path.dirname(os.path.abspath(__file__))
STAGE, CAP = sys.argv[1], float(sys.argv[2]); PER = 0.05; KEY = open(os.path.expanduser("~/.nanobanana3_key")).read().strip()
URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-nano-banana-3:generateContent"; lock = threading.Lock(); n = {"c": 0}
BASE, _, ARM = STAGE.partition("_")  # ARM: "" plain | "rules" orientation rules only | "view" ARCADE-derived view + rules (arcade_views.py)
split = "test" if BASE == "test50" else "train"; OUT = f"{H}/out25{'_' + ARM if ARM else ''}/{split}"; os.makedirs(OUT, exist_ok=True)
VIEW = {r["file_name"]: r["view"] for r in csv.DictReader(open(f"{H}/arcade_views.csv")) if r["split"] == split}
PREDF = {"predclip": f"{H}/arcade_views_pred.csv",  # DeepCORO-CLIP view classifier (pvc2 run, 3-seed ensemble), 2026-12-14
         "predjepa": "/media/data1/datasets/DeepCoro/procedure_classifier_retrain_20261209/train_v0/runs/20261212-1300-pvc2_jepa_v2/view/arcade_views_pred_jepa.csv"}
PRED = {r["file_name"]: r for r in csv.DictReader(open(PREDF[ARM])) if r["split"] == split} if ARM in PREDF else {}
def prompt(im):
    if ARM in PREDF:  # predicted view name + angles, as DICOM would give at MHI (no left/right system stated)
        r = PRED[im["file_name"]]; return prompt_for(r["view_class"], (float(r["primary_angle"]), float(r["secondary_angle"])))
    if ARM == "rules": return VIEW_RULES + " " + PROMPT
    if ARM == "view": return (f"This frame is a {VIEW[im['file_name']]}. " if VIEW.get(im["file_name"]) else "") + VIEW_RULES + " " + PROMPT
    return PROMPT
ann = json.load(open(f"{R}/{split}/annotations/{split}.json")); ims = sorted(ann["images"], key=lambda i: i["id"])
if BASE == "test50": ims = ims[:50]; reps = (0,)
else: ims = ims[2:]; reps = tuple(int(x) for x in sys.argv[3].split(",")) if len(sys.argv) > 3 else (0,)  # Robert 2026-12-13: one NB3 run per image (was 2). first two = few-shot examples of the 13-class pilot, excluded everywhere
def call(im, r):
    stem = f"{OUT}/{im['file_name'][:-4]}_r{r}"
    if os.path.exists(stem + ".json"): return
    with lock:
        if n["c"] * PER >= CAP: return
        n["c"] += 1
    body = {"contents": [{"parts": [{"text": prompt(im)}, {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(open(f"{R}/{split}/images/{im['file_name']}", "rb").read()).decode()}}]}],
            "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]}}
    for t in range(4):
        try:
            t0 = time.time(); q = requests.post(URL, headers={"x-goog-api-key": KEY}, json=body, timeout=300)
            if q.status_code == 200: break
            if q.status_code in (429, 500, 503): time.sleep(20 * (t + 1)); continue
            if q.status_code == 403: print("BILLING_403", flush=True); os._exit(3)
            json.dump({"http": q.status_code, "err": q.text[:400]}, open(stem + ".json", "w")); return
        except requests.RequestException: time.sleep(20)
    else: json.dump({"http": "failed"}, open(stem + ".json", "w")); return
    j = q.json(); meta = {"http": 200, "sec": round(time.time() - t0, 1), "usage": j.get("usageMetadata"), "image": False}
    for p in j.get("candidates", [{}])[0].get("content", {}).get("parts", []):
        d = p.get("inlineData") or p.get("inline_data")
        if d: open(stem + ".png", "wb").write(base64.b64decode(d["data"])); meta["image"] = True
    json.dump(meta, open(stem + ".json", "w"))
jobs = [(im, r) for r in reps for im in ims]; print(STAGE, len(jobs), "jobs", flush=True)
with cf.ThreadPoolExecutor(6) as ex: list(ex.map(lambda a: call(*a), jobs))
print("DONE calls", n["c"], flush=True)
