"""GOAL.md step 5a: per-segment crop coverage of the deployed model v19.2 on MHI VALIDATION studies (never test).
Random sample (seed 0) of N studies from curated_v16 val_bags.json (the bags v19 was validated on). For each study and segment:
number of pass-2 crops, crop mass, pass-1 mask mass (sum of token fractions), plus the model's severity / binary output
(parity check vs the saved epoch_02_val predictions). Output: diag/crops_v19_val.parquet (study x segment, UIDs stay on server).
Usage: diag_crops_v19.py N DEVICE"""
import ctypes, json, sys, time
ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
from pathlib import Path
CODE = Path("/media/data1/models/DeepCORO_JEPA/code_v19"); W = Path("/media/data1/models/DeepCORO_JEPA/v19")
sys.path[:0] = [str(CODE), str(CODE / "deepcoro_model")]
import numpy as np, pandas as pd, torch
from types import SimpleNamespace
from inference import build_model
from integrated_data import load_video_clip
from integrated_study import measured_forward
N, dev = int(sys.argv[1]), sys.argv[2]
OUT = Path(__file__).parent / "crops_v19_val.parquet"
bags = json.load(open("/volume/DeepCoro/experiments/cohorts/curated_v16/val_bags.json"))["studies"]
rng = np.random.default_rng(0); pick = rng.choice(len(bags), min(N, len(bags)), replace=False)
model, mc = build_model(W, dev)
args = SimpleNamespace(device=dev, full_res=224, crop_res=320, max_views=12, crops_per_group=4, frame_sampling="peak_s2", train_blocks=0)
rows, t0 = [], time.time()
for k, i in enumerate(pick):
    s = bags[i]; files = s["FileNames"]; files = eval(files) if isinstance(files, str) else files
    try:
        clips = [load_video_clip(f, sampling="peak_s2") for f in files[:12]]
        with torch.inference_mode():
            r = measured_forward(model, clips, args)
    except Exception as e:
        rows.append({"uid": s["StudyInstanceUID"], "error": repr(e)[:200]}); continue
    frac = r["mask_fractions"].float()  # views x tokens x groups (as used for pooling)
    ax = [d for d in range(frac.ndim) if frac.shape[d] == len(model.groups)]
    mass = frac.sum(dim=tuple(d for d in range(frac.ndim) if d != ax[-1])).cpu().numpy() if ax else None
    for gi, g in enumerate(model.groups):
        cs = [c for c in r["crop_specs"] if c.group == gi]
        rows.append({"uid": s["StudyInstanceUID"], "segment": g, "n_crops": len(cs), "crop_mass": float(sum(c.mass for c in cs)),
                     "n_views": len(clips), "pass1_mass": float(mass[gi]) if mass is not None else np.nan,
                     "sev": float(r["severity"][gi]), "bin": float(r["binary_probability"][gi])})
    if k % 50 == 0:
        print(f"{k}/{len(pick)} {time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_parquet(OUT)
pd.DataFrame(rows).to_parquet(OUT); print(f"DIAG_CROPS_DONE {len(pick)} studies {time.time()-t0:.0f}s")
