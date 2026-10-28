"""Run an Algorithm 4 ensemble on pilot videos: pick the K most-opacified frames, save masks,
confidence and 7-model agreement per frame, plus DICOM calibration. Shard with --shard i --nshards n."""
import argparse, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, pydicom, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_ensemble, segment_frames
from deepcoro.hub import SEGMENTATION_FILES, resolve_models
from deepcoro.models import load_model


def read_avi(path):
    cap = cv2.VideoCapture(path); frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    return np.stack(frames) if frames else None


def calibration(dcm):
    try:
        ds = pydicom.dcmread(dcm, stop_before_pixels=True)
        sp, sd, spat = float(ds.ImagerPixelSpacing[0]), float(ds.DistanceSourceToDetector), float(ds.DistanceSourceToPatient)
        return dict(mm_per_px=sp * spat / sd, fps=float(ds.get("RecommendedDisplayFrameRate", np.nan) or np.nan),
                    primary=float(ds.get("PositionerPrimaryAngle", np.nan)), secondary=float(ds.get("PositionerSecondaryAngle", np.nan)))
    except Exception as e:
        return dict(mm_per_px=np.nan, calib_error=str(e)[:80])


def pick_frames(vessel_area, k, gap=4):
    order, chosen = np.argsort(-vessel_area), []
    for i in order:
        if all(abs(i - j) >= gap for j in chosen): chosen.append(int(i))
        if len(chosen) == k: break
    return sorted(chosen)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="pilot_videos.parquet"); ap.add_argument("--out", default="pilot_masks")
    ap.add_argument("--ckpt-dir", default=None, help="dir of fine-tuned members (m*_*/best.pt); default released")
    ap.add_argument("--k", type=int, default=3); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.ckpt_dir:
        root = resolve_models(None, local_files_only=True); models = []
        for i, f in enumerate(SEGMENTATION_FILES):
            m = load_model(root / f, a.device); p = list(Path(a.ckpt_dir).glob(f"m{i}_*/best.pt"))
            if p: m.load_state_dict(torch.load(p[0], map_location=a.device))
            models.append(m.eval())
    else:
        models = load_ensemble(a.device)
    scout = models[0]
    vids = pd.read_parquet(a.videos).reset_index(drop=True)
    vids = vids.iloc[a.shard::a.nshards]; rows = []; t0 = time.time()
    for n, r in enumerate(vids.itertuples()):
        stem = Path(r.FileName).name.replace(".dcm.avi", ""); f = out / f"{stem}.npz"
        rec = dict(FileName=r.FileName, StudyInstanceUID=r.StudyInstanceUID, npz=str(f), **calibration(r.DICOMPath))
        try:
            if not f.exists():
                fr = read_avi(r.FileName)
                if fr is None: raise ValueError("unreadable avi")
                cand = np.arange(0, len(fr), 2)
                with torch.inference_mode():
                    p, _ = segment_frames([scout], fr[cand], a.device, batch=16)
                area = (p.float().argmax(1) > 0).flatten(1).sum(1).numpy()
                idx = cand[pick_frames(area, a.k)]
                probs, agree = segment_frames(models, fr[idx], a.device)
                pf = probs.float()
                np.savez_compressed(f, frame_idx=idx, img=fr[idx], pred=pf.argmax(1).numpy().astype(np.uint8),
                                    conf=(pf.max(1).values.numpy() * 255).astype(np.uint8), agree=(agree.float().numpy() * 255).astype(np.uint8),
                                    vessel_area_curve=np.interp(np.arange(len(fr)), cand, area).astype(np.float32))
            rec["ok"] = True
        except Exception as e:
            rec.update(ok=False, error=str(e)[:120])
        rows.append(rec)
        if n % 100 == 0:
            print(f"shard {a.shard}: {n}/{len(vids)} {(time.time()-t0)/(n+1):.2f}s/video", flush=True)
    pd.DataFrame(rows).to_parquet(out / f"index_shard{a.shard}.parquet")
    print("done", flush=True)


if __name__ == "__main__":
    main()
