"""OCR the report panel burned into each Labelbox review video (right of the angiogram grid) and parse findings.
Videos are downloaded to a scratch folder (untrusted media, read only as images); output reports_ocr.parquet."""
import json, re, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, pandas as pd

SCR = Path(sys.argv[1]); SCR.mkdir(parents=True, exist_ok=True)
rows = [(name, json.loads(l)) for name in ("review_B_single", "review_A_ab") for l in open(f"exports/{name}.ndjson")]


def ocr(item):
    name, x = item; gk = x["data_row"]["global_key"]; mp4 = SCR / f"{name}_{gk}.mp4"
    try:
        if not mp4.exists(): urllib.request.urlretrieve(x["data_row"]["row_data"], mp4)
        c = cv2.VideoCapture(str(mp4)); n = int(c.get(7)); c.set(1, n // 2); ok, f = c.read()
        panel = f[:, 1205:]; png = SCR / f"{name}_{gk}.png"; cv2.imwrite(str(png), cv2.resize(panel, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
        txt = subprocess.run(["tesseract", str(png), "-", "--psm", "6"], capture_output=True, text=True).stdout
        return dict(project=name, global_key=gk, data_row_id=x["data_row"]["id"], text=txt)
    except Exception as e:
        return dict(project=name, global_key=gk, data_row_id=x["data_row"]["id"], text="", error=str(e)[:200])


with ThreadPoolExecutor(12) as ex: out = list(ex.map(ocr, rows))
pd.DataFrame(out).to_parquet("reports_ocr.parquet"); print("done", len(out), sum(bool(o["text"]) for o in out))
