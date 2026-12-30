"""Step 4: per-frame segment areas over the whole video, for contrast filling-time (TIMI-frame-count-like) features.

One segmentation model (member 0, single-model rule) labels every frame of each left-coronary, contrast-positive
video of the LAD physiology studies. Saves per video the (n_frames, 26) pixel count per class and the frame rate."""
import argparse, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
from crops import VASO
from extract import load_members, read_avi, to_batch

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="filling_v1"); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--member", type=int, default=0)
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--bs", type=int, default=16)
a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)
lab = pd.read_parquet("../step1/lad_physiology_labels.parquet")
vids = pd.concat([pd.read_parquet(f) for f in ["../step2/pilot_videos.parquet", "phys_trainval_videos.parquet", "val_videos.parquet", "test_videos.parquet"]]).drop_duplicates("FileName")
vids = vids[vids.StudyInstanceUID.isin(lab.StudyInstanceUID)]
vv = pd.read_parquet(VASO, columns=["FileName", "main_structure_name", "contrast_agent_class"]).drop_duplicates("FileName").set_index("FileName")
vids = vids[vids.FileName.map(vv.main_structure_name).eq("Left Coronary") & vids.FileName.map(vv.contrast_agent_class).fillna(1).ne(0)].reset_index(drop=True)
vids = vids.iloc[a.shard::a.nshards]; print("videos", len(vids), flush=True)
seg = load_members([a.member], "../frozen/v1", a.device)[0]; t0 = time.time()
for n, r in enumerate(vids.itertuples()):
    f = out / f"{Path(r.FileName).name.replace('.dcm.avi', '')}.npz"
    if f.exists(): continue
    try:
        fr = read_avi(r.FileName); fps = cv2.VideoCapture(r.FileName).get(cv2.CAP_PROP_FPS); h, w = fr.shape[-2:]; counts = []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(fr), a.bs):
                lab_ = seg(to_batch(fr[i:i + a.bs], a.device)).float()[:, :, :h, :w].argmax(1)
                counts.append(torch.stack([(lab_ == c).sum((1, 2)) for c in range(26)], 1).cpu().numpy())
        np.savez(f, counts=np.concatenate(counts).astype(np.int32), fps=np.float32(fps), uid=r.StudyInstanceUID)
    except Exception as e:
        print("error", f.stem, str(e)[:120], flush=True)
    if n % 200 == 0: print(f"{n}/{len(vids)} {(time.time() - t0) / (n + 1):.2f}s/video", flush=True)
print("done", flush=True)
