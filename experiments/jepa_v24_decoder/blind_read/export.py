"""Export the blind read to work/export (mode 700). Prints counts only, never the method. export.py [OUTDIR]"""
import json, os, re, io, sys, time, requests, numpy as np, labelbox as lb
from PIL import Image
os.umask(0o077); B = os.path.dirname(os.path.abspath(__file__)); O = sys.argv[1] if len(sys.argv) > 1 else f"{B}/work/export"; os.makedirs(O, exist_ok=True)
key = open(os.path.expanduser("~/.labelbox_key")).read().strip(); c = lb.Client(api_key=key); p = c.get_project(json.load(open(f"{B}/project_ids.json"))["project_id"])
def get(u):
    for i in range(6):
        r = requests.get(u, headers={"Authorization": "Bearer " + key}, timeout=60)
        if r.status_code == 200: return r.content
        time.sleep(5 * (i + 1))
    r.raise_for_status()
t = p.export(params=dict(data_row_details=True, label_details=True, performance_details=True)); t.wait_till_done(); n = nr = no = 0; un = set()
sys.path.insert(0, B); from labelbox_blind import TOOLS
code = {v: k for k, v in TOOLS.items()}
for r in t.get_buffered_stream():
    j = r.json; L = [l for q in j["projects"].values() for l in q["labels"]]
    if not L: continue
    l = max(L, key=lambda x: x["label_details"]["created_at"]); g = j["data_row"]["global_key"]; M = np.zeros((512, 512), np.uint8); rate = None; prob = []
    for o in l["annotations"]["objects"]:
        a = np.array(Image.open(io.BytesIO(get(o["mask"]["url"]))).convert("L")) > 127; assert a.shape == (512, 512), a.shape
        if o["name"] not in code: un.add(o["name"]); continue
        M[a] = code[o["name"]]; no += 1
    for q in l["annotations"]["classifications"]:
        if "radio_answer" in q: rate = int((q["radio_answer"].get("value") or q["radio_answer"]["name"])[0])
        if "checklist_answers" in q: prob = [x.get("value") or x["name"] for x in q["checklist_answers"]]
    n += 1; nr += rate is not None; np.savez_compressed(f"{O}/{g}.npz", mask=M, rating=-1 if rate is None else rate, problems=np.array(prob, str))
print("rows", n, "with a rating", nr, "vessel pieces", no, "unknown names", len(un))
