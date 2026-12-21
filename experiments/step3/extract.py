"""Per-video segmentation-guided features (Steps 3/4).

For each video: scout the most-opacified frames, run the (fine-tuned) SYNTAX ensemble and the stenosis
decoder, then per SYNTAX segment and frame compute geometry (centerline length, diameter profile in mm),
stenosis-probability statistics inside the segment, and mask-pooled encoder features.
Outputs one npz (masks/maps for figures) and one row per (video, frame, segment) in a parquet shard."""
import argparse, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, pydicom, torch
import segmentation_models_pytorch as smp
from scipy import ndimage
from skimage.morphology import skeletonize
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "step2"))
from deepcoro.hub import SEGMENTATION_FILES, resolve_models
from deepcoro.models import load_model
from deepcoro.preprocessing import process_image

N_CLASSES = 26
torch.set_num_threads(4); cv2.setNumThreads(2)


def read_avi(path):
    cap = cv2.VideoCapture(path); frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    return np.stack(frames) if frames else None


def mm_per_px(dcm):
    try:
        ds = pydicom.dcmread(dcm, stop_before_pixels=True)
        return float(ds.ImagerPixelSpacing[0]) * float(ds.DistanceSourceToPatient) / float(ds.DistanceSourceToDetector)
    except Exception:
        return np.nan


def load_members(members, ckpt_dir, device):
    root = resolve_models(None, local_files_only=True); out = []
    for i in members:
        m = load_model(root / SEGMENTATION_FILES[i], device)
        p = list(Path(ckpt_dir).glob(f"m{i}_*/best.pt")) if ckpt_dir else []
        if p: m.load_state_dict(torch.load(p[0], map_location=device))
        out.append(m.eval())
    return out


def load_stenosis(path, device):
    arch = Path(path).parent.name.split("_")[-1]
    m = getattr(smp, arch)(encoder_weights=None, in_channels=3, classes=1); m.load_state_dict(torch.load(path, map_location=device))
    return m.to(device).eval()


def to_batch(frames, device):
    """Normalised 3-channel batch, zero-padded (normalised background) to a multiple of 32 like the released inference."""
    x = torch.stack([process_image(f) for f in frames]).repeat(1, 3, 1, 1).to(device)
    h, w = x.shape[-2:]
    return torch.nn.functional.pad(x, (0, (-w) % 32, 0, (-h) % 32))


@torch.inference_mode()
def run_models(seg, sten, frames, device):
    x = to_batch(frames, device); h, w = frames.shape[-2:]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = torch.stack([m(x).float() for m in seg])[..., :h, :w]; feats = seg[0].encoder(x)[-2].float()  # stride-16, 256 ch
        sp = sten(x).float().sigmoid()[:, 0, :h, :w]
    mean = logits.mean(0); lab = mean.argmax(1)
    agree = (logits.argmax(2) == lab[None]).float().mean(0)
    return lab.cpu().numpy().astype(np.uint8), mean.softmax(1).max(1).values.cpu().numpy(), agree.cpu().numpy(), sp.cpu().numpy(), feats


def segment_rows(lab, conf, agree, sp, feats, mmpx):
    """Per-class geometry + stenosis stats + pooled features for one frame.
    One skeleton and one distance transform on the whole vessel tree: diameters are measured to the
    background, not to the neighbouring segment's boundary."""
    vessel = lab > 0
    dist = ndimage.distance_transform_edt(vessel); sk = skeletonize(vessel)
    fh, fw = feats.shape[-2:]
    small = torch.from_numpy(cv2.resize(lab, (fw, fh), interpolation=cv2.INTER_NEAREST)).to(feats.device).long()
    onehot = torch.nn.functional.one_hot(small.flatten(), N_CLASSES).float()  # (hw, C)
    pooled = (onehot.T @ feats.flatten(1).T) / onehot.sum(0).clamp(min=1)[:, None]  # (C, 256)
    pooled = pooled.half().cpu().numpy()
    kernel = np.ones((7, 7), np.uint8); rows = []
    for c in np.unique(lab):
        if c == 0: continue
        m = lab == c; area = int(m.sum())
        if area < 30: continue
        skc = sk & m; d = 2 * dist[skc] * mmpx if skc.any() else np.array([np.nan])
        spm = sp[cv2.dilate(m.astype(np.uint8), kernel) > 0]
        med = np.nanmedian(d)
        rows.append(dict(cls=int(c), area_mm2=area * mmpx ** 2, length_mm=skc.sum() * mmpx, diam_med=med, diam_p10=np.nanpercentile(d, 10),
                         diam_min=np.nanmin(d), narrow_p5=np.nanpercentile(d, 5) / med if med > 0 else np.nan,
                         sten_max=float(spm.max()), sten_mean=float(spm.mean()), sten_area_mm2=float((spm > 0.5).sum() * mmpx ** 2),
                         conf=float(conf[m].mean()), agree=float(agree[m].mean()), feat=pooled[c]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--members", default="0,1,2"); ap.add_argument("--ckpt-dir", default=None); ap.add_argument("--stenosis", required=True)
    ap.add_argument("--k", type=int, default=3); ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--save-maps", type=int, default=1)
    a = ap.parse_args(); out = Path(a.out); (out / "maps").mkdir(parents=True, exist_ok=True)
    seg = load_members([int(i) for i in a.members.split(",")], a.ckpt_dir, a.device); sten = load_stenosis(a.stenosis, a.device)
    vids = pd.read_parquet(a.videos).reset_index(drop=True).iloc[a.shard::a.nshards]
    shard_file = out / f"features_shard{a.shard}.parquet"
    done = set(pd.read_parquet(shard_file).FileName) if shard_file.exists() else set()
    rows, status, t0 = [], [], time.time()
    for n, r in enumerate(vids.itertuples()):
        if r.FileName in done: continue
        try:
            fr = read_avi(r.FileName)
            if fr is None or len(fr) < 3: raise ValueError("unreadable/short avi")
            mmpx = mm_per_px(r.DICOMPath); mmpx_used = mmpx if np.isfinite(mmpx) else 0.2
            cand = np.arange(0, len(fr), 3)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                area = np.concatenate([(seg[0](to_batch(fr[cand[i:i + 24]], a.device)).argmax(1) > 0).flatten(1).sum(1).cpu().numpy() for i in range(0, len(cand), 24)])
            order, idx = np.argsort(-area), []
            for i in order:
                if all(abs(cand[i] - j) >= 4 for j in idx): idx.append(int(cand[i]))
                if len(idx) == a.k: break
            idx = sorted(idx)
            lab, conf, agree, sp, feats = run_models(seg, sten, fr[idx], a.device)
            for j, fi in enumerate(idx):
                for s in segment_rows(lab[j], conf[j], agree[j], sp[j], feats[j], mmpx_used):
                    rows.append(dict(FileName=r.FileName, StudyInstanceUID=r.StudyInstanceUID, frame=fi, mm_per_px=mmpx, **s))
            if a.save_maps:
                np.savez_compressed(out / "maps" / (Path(r.FileName).name.replace(".dcm.avi", "") + ".npz"), frame_idx=np.array(idx), img=fr[idx], lab=lab,
                                    sten=(sp * 255).astype(np.uint8), agree=(agree * 255).astype(np.uint8))
            status.append(dict(FileName=r.FileName, ok=True, n_frames=len(fr)))
        except Exception as e:
            status.append(dict(FileName=r.FileName, ok=False, error=str(e)[:150]))
        if n % 200 == 0:
            print(f"shard {a.shard}: {n}/{len(vids)} {(time.time()-t0)/(n+1):.2f}s/video", flush=True)
        if len(status) % 500 == 0: flush(rows, status, shard_file, out, a.shard); rows = []
    flush(rows, status, shard_file, out, a.shard); print("done", flush=True)


def flush(rows, status, shard_file, out, shard):
    if rows:
        df = pd.DataFrame(rows); df["feat"] = df.feat.map(lambda v: v.tobytes())
        if shard_file.exists(): df = pd.concat([pd.read_parquet(shard_file), df])
        df.to_parquet(shard_file)
    pd.DataFrame(status).to_parquet(out / f"status_shard{shard}.parquet")


if __name__ == "__main__":
    main()
