import sys, os, json, base64, io, time, requests, numpy as np, pandas as pd, concurrent.futures as cf
from PIL import Image
H = "/volume/DeepCoro/experiments/nb3_arcade_pilot"; sys.path.insert(0, H); sys.argv = ["x", "score"]
import importlib.util; spec = importlib.util.spec_from_file_location("pm", f"{H}/maskcond/pilot_maskcond.py"); pm = importlib.util.module_from_spec(spec); spec.loader.exec_module(pm)
from segments25 import prompt_side, PAL
S = "/volume/DeepCoro/experiments/nb3_arcade_pilot/blind_read/work"; D = "/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3"; os.makedirs(f"{S}/X", exist_ok=True)
sd = pd.read_csv(f"{S}/side30.csv"); V4 = np.load(f"{S}/v4_30.npy")
def call(k):
    r = sd.iloc[k]; out = f"{S}/X/{r.frame_id}.png"
    if os.path.exists(out): return
    view = None if r.dicom_view == "Other" else r.dicom_view
    txt = prompt_side(r.side, r.dominance, view, (float(r.primary_angle), float(r.secondary_angle))) + pm.ATT
    m = np.zeros((512, 512, 3), np.uint8)
    for c in range(1, 26): m[V4[k] == c] = PAL[c]
    im = np.array(Image.open(f"{D}/frames/{r.frame_id}.png").convert("L"))
    body = {"contents": [{"parts": [{"text": txt}, {"inline_data": {"mime_type": "image/png", "data": pm.png(im)}}, {"inline_data": {"mime_type": "image/png", "data": pm.png(pm.ATLAS)}}]}],
            "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]}}
    for t in range(4):
        q = requests.post(pm.URL, headers={"x-goog-api-key": pm.KEY}, json=body, timeout=300)
        if q.status_code == 200: break
        time.sleep(20 * (t + 1))
    for p in q.json().get("candidates", [{}])[0].get("content", {}).get("parts", []):
        d = p.get("inlineData") or p.get("inline_data")
        if d: open(out, "wb").write(base64.b64decode(d["data"]))
with cf.ThreadPoolExecutor(5) as ex: list(ex.map(call, range(len(sd))))
print(len(os.listdir(f"{S}/X")))
