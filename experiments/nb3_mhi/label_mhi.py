"""NB3 pseudo-labels on ANONYMIZED MHI key frames (Robert approved 2026-12-12 after 20-frame review): E_segments x2 + D_vessel_fewshot x1, $300 cap. Nano Banana 3 (gemini-nano-banana-3) ARCADE pilot. Public ARCADE test images only (no MHI data). Robert approved 2026-12-11 (~$85 cap).
Arms: A vessel binary mask (2 repeats), B vessel-territory colour map (RCA/LM/LAD/LCx), C stenosis blobs (stenosis track),
D vessel binary with 2 ARCADE train examples (few-shot). Resumable: one PNG + one JSON per call in out/<arm>/.
Budget guard: stops when the estimated spend reaches $85 (conservative $0.05/call incl. thinking tokens)."""
import base64, io, json, os, sys, time, threading, concurrent.futures as cf, requests, numpy as np
from PIL import Image, ImageDraw
R = "/media/data1/datasets/DeepCoro_CLIP/arcade"; OUT = "/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v1/nb3"; sys.path.insert(0, "/volume/DeepCoro/experiments/nb3_arcade_pilot"); from segments import PROMPT as P_SEG
MHI = "/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v1"
KEY = open(os.path.expanduser("~/.nanobanana3_key")).read().strip()
URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-nano-banana-3:generateContent"
CAP, PER_CALL = 300.0, 0.05  # smoke call: 1,186 in + 1,120 image out + 2,467 thinking tokens ~ $0.045
lock = threading.Lock(); spent = {"calls": 0}
def b64(p): return base64.b64encode(open(p, "rb").read()).decode()
def png_b64(arr): b = io.BytesIO(); Image.fromarray(arr).save(b, "PNG"); return base64.b64encode(b.getvalue()).decode()
def mask_from(ann, img, cats=None):
    m = Image.new("L", (img["width"], img["height"]), 0); d = ImageDraw.Draw(m)
    for a in ann["annotations"]:
        if a["image_id"] == img["id"] and (cats is None or a["category_id"] in cats):
            for poly in a["segmentation"]: d.polygon(list(map(float, poly)), fill=255)
    return np.array(m)
SYN = json.load(open(f"{R}/syntax/test/annotations/test.json")); STE = json.load(open(f"{R}/stenosis/test/annotations/test.json"))
TR = json.load(open(f"{R}/syntax/train/annotations/train.json"))
P_VESSEL = ("This is an X-ray coronary angiogram frame. Produce a binary segmentation mask of the contrast-filled coronary arteries: "
            "pure white (255) on every pixel belonging to a coronary artery, pure black (0) everywhere else. Same size and alignment as the input. "
            "Do not draw catheters, ribs or the spine.")
P_TERR = ("This is an X-ray coronary angiogram frame. Produce a colour segmentation map, same size and alignment as the input, black (0,0,0) background. "
          "Colour each visible coronary artery by territory with these exact flat colours and no shading: right coronary artery and its branches "
          "(PDA, posterolateral) pure red (255,0,0); left main pure yellow (255,255,0); left anterior descending and diagonals pure green (0,255,0); "
          "left circumflex and obtuse marginals pure blue (0,0,255). Do not draw catheters, ribs or the spine.")
P_STEN = ("This is an X-ray coronary angiogram frame. Find every significant coronary stenosis (a focal luminal narrowing of a contrast-filled artery). "
          "Output a black image, same size and alignment as the input, with a filled pure white blob covering each stenosis and nothing else. "
          "If there is no stenosis, output an all-black image.")
fs = TR["images"][:2]
FEWSHOT = []
for im in fs:
    FEWSHOT += [{"text": "Example input angiogram:"}, {"inline_data": {"mime_type": "image/png", "data": b64(f"{R}/syntax/train/images/{im['file_name']}")}},
                {"text": "Its correct vessel mask:"}, {"inline_data": {"mime_type": "image/png", "data": png_b64(mask_from(TR, im))}}]
def call(arm, rep, img, split):
    o = f"{OUT}/{arm}"; os.makedirs(o, exist_ok=True); stem = f"{o}/{img['file_name'][:-4]}_r{rep}"
    if os.path.exists(stem + ".json"): return
    with lock:
        if spent["calls"] * PER_CALL >= CAP: return
        spent["calls"] += 1
    src = {"type": "inline_data"} ; parts = []
    if arm == "D_vessel_fewshot": parts += FEWSHOT + [{"text": "Now the new angiogram:"}]
    parts += [{"text": {"A_vessel": P_VESSEL, "D_vessel_fewshot": P_VESSEL, "B_territory": P_TERR, "C_stenosis": P_STEN, "E_segments": P_SEG}[arm]},
              {"inline_data": {"mime_type": "image/png", "data": b64((f"{MHI}/frames/{img['file_name']}" if split == "mhi" else f"{R}/{split}/train/images/{img['file_name']}"))}}]
    body = {"contents": [{"parts": parts}], "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]}}
    for t in range(4):
        try:
            t0 = time.time(); r = requests.post(URL, headers={"x-goog-api-key": KEY}, json=body, timeout=300)
            if r.status_code == 200: break
            if r.status_code in (429, 500, 503): time.sleep(20 * (t + 1)); continue
            json.dump({"http": r.status_code, "err": r.text[:500]}, open(stem + ".json", "w")); return
        except requests.RequestException as e: time.sleep(20)
    else:
        json.dump({"http": "failed_retries"}, open(stem + ".json", "w")); return
    j = r.json(); meta = {"http": 200, "sec": round(time.time() - t0, 1), "usage": j.get("usageMetadata"), "image": False}
    try:
        for p in j["candidates"][0]["content"]["parts"]:
            d = p.get("inlineData") or p.get("inline_data")
            if d: open(stem + ".png", "wb").write(base64.b64decode(d["data"])); meta["image"] = True
            elif "text" in p: meta["text"] = p["text"][:300]
    except (KeyError, IndexError): meta["raw"] = json.dumps(j)[:500]
    json.dump(meta, open(stem + ".json", "w"))
import pandas as pd
K = pd.read_csv(f"{MHI}/keep.csv"); TRI = [{"file_name": f + ".png"} for f in K.loc[K.keep, "frame_id"]][:2000]
jobs = [("E_segments", r, im, "mhi") for r in (0, 1) for im in TRI] + [("D_vessel_fewshot", 0, im, "mhi") for im in TRI]
print(len(jobs), "jobs", flush=True)
with cf.ThreadPoolExecutor(6) as ex:
    for i, _ in enumerate(ex.map(lambda a: call(*a), jobs)):
        if i % 50 == 0: print(time.strftime("%H:%M"), i, "calls this run", spent["calls"], flush=True)
print("PILOT_DONE calls", spent["calls"], flush=True)
