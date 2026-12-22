"""Higher-resolution EchoJEPA tokens around small segments (distal LAD/LCX, PDA, posterolateral, whole LAD).

At 224 px a distal LAD covers a handful of tokens. Per video and segment group, the same 16-frame clip as
tokens.py is segmented at native resolution; a square box around the group's pixels (all 16 frames, plus a
margin, at least MIN_SIDE px) is cropped, resized to 224 and encoded by the same EJ-FT ViT-L. Tokens are
pooled over the group's mask inside the crop. Saves per video and group: pooled (1024,), crop mean (1024,),
mask mass (tokens) and the crop side in native pixels; groups with too few pixels are left out."""
import argparse, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
import torch.nn.functional as F
from extract import load_members, read_avi, to_batch
from tokens import MEAN, P, RES, STD, T, load_echojepa

GROUPS = {"dist_lad": [8], "dist_lcx": [16], "lad": [6, 7, 8], "pda": [4, 19], "posterolateral": [20, 21, 22, 23],
          # every remaining report segment (fit_heads.SEG_CLS mapping), for the all-segment study model (crop v4)
          "prox_rca": [1], "mid_rca": [2], "dist_rca": [3], "left_main": [5], "prox_lad": [6], "mid_lad": [7], "D1": [9, 10],
          "D2": [11, 12], "prox_lcx": [13], "mid_lcx": [13, 16], "om1": [15], "om2": [24], "bx": [14], "lvp": [17, 18, 25]}
ALL_SEGMENTS = ["prox_rca", "mid_rca", "dist_rca", "pda", "posterolateral", "left_main", "prox_lad", "mid_lad", "dist_lad", "D1", "D2",
                "prox_lcx", "mid_lcx", "dist_lcx", "om1", "om2", "bx", "lvp"]
MIN_PIX, MIN_SIDE, MARGIN = 200, 128, 24
# VasoVision main structure allowed per group (from main_structure_name); a distal LAD mask in a right coronary video
# is a catheter. Videos without contrast (contrast_agent_class 0) are skipped for every group.
ALLOWED = {"dist_lad": {"Left Coronary"}, "dist_lcx": {"Left Coronary"}, "lad": {"Left Coronary"},
           "pda": {"Right Coronary", "Left Coronary"}, "posterolateral": {"Right Coronary", "Left Coronary"}}
ALLOWED |= {g: {"Right Coronary"} for g in ["prox_rca", "mid_rca", "dist_rca"]}
ALLOWED |= {g: {"Left Coronary"} for g in ["left_main", "prox_lad", "mid_lad", "D1", "D2", "prox_lcx", "mid_lcx", "om1", "om2", "bx", "lvp"]}
VASO = "/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2017-2024_VIDEO_LEVEL_with_status_and_split.parquet"
MIN_FRAMES, LINE_LIN, LINE_LEN = 3, 0.995, 150


def clean_mask(M):
    """M: (T,H,W) bool group mask over the clip. Drops union components seen in fewer than MIN_FRAMES frames
    (segmentation flicker) and very long, near-perfectly straight components (catheters / guide wires)."""
    u = M.any(0); n, lab = cv2.connectedComponents(u.astype(np.uint8), connectivity=8); keep = np.zeros_like(u)
    for i in range(1, n):
        comp = lab == i
        if (M[:, comp].any(1)).sum() < MIN_FRAMES: continue
        ys, xs = np.nonzero(comp)
        if len(ys) > 20:
            ev = np.sort(np.linalg.eigvalsh(np.cov(np.stack([ys, xs]).astype(float))))[::-1]
            if ev[0] / max(ev.sum(), 1e-9) > LINE_LIN and 4 * np.sqrt(max(ev[0], 0)) > LINE_LEN: continue
        keep |= comp
    return M & keep[None]


def track_boxes(M, h, w, margin=16, min_side=96):
    """Per-frame square boxes that follow the group mask (centroid, linearly filled over empty frames, smoothed over
    3 frames). Side = 90th percentile of the per-frame extents + 2 * margin, so the vessel is magnified and cardiac
    motion is largely removed. M: (T,H,W) bool. Returns (T,2) top-left corners and the side."""
    T = M.shape[0]; c = np.full((T, 2), np.nan); ext = []
    for t in range(T):
        ys, xs = np.nonzero(M[t])
        if len(ys): c[t] = (ys.mean(), xs.mean()); ext.append(max(ys.max() - ys.min(), xs.max() - xs.min()))
    ok = ~np.isnan(c[:, 0]); idx = np.arange(T)
    for k in range(2): c[:, k] = np.interp(idx, idx[ok], c[ok, k])
    c = np.stack([np.convolve(np.pad(c[:, k], 1, mode="edge"), np.ones(3) / 3, mode="valid") for k in range(2)], 1)
    side = int(min(max(np.percentile(ext, 90) + 2 * margin, min_side), h, w))
    y0 = np.clip(np.round(c[:, 0] - side / 2), 0, h - side).astype(int); x0 = np.clip(np.round(c[:, 1] - side / 2), 0, w - side).astype(int)
    return np.stack([y0, x0], 1), side


def box(m, h, w):
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min() - MARGIN, ys.max() + MARGIN, xs.min() - MARGIN, xs.max() + MARGIN
    side = int(min(max(y1 - y0, x1 - x0, MIN_SIDE), h, w)); cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0 = int(np.clip(cy - side // 2, 0, h - side)); x0 = int(np.clip(cx - side // 2, 0, w - side))
    return y0, x0, side


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True); ap.add_argument("--tok", required=True, help="tokens.py output (clip indices)")
    ap.add_argument("--out", required=True); ap.add_argument("--ckpt-dir", default="../frozen/v1"); ap.add_argument("--members", default="0,1,2")
    ap.add_argument("--echojepa", default="../frozen/echojepa/ej_ft_ep15_encoder.pt")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--out-res", type=int, default=RES, help="crop size fed to the encoder (RoPE ViT accepts any multiple of 16)")
    ap.add_argument("--track", action="store_true", help="per-frame boxes following the mask (crop v3) instead of one box over the clip")
    ap.add_argument("--clips-only", action="store_true", help="only the --save-clips groups, no encoder pass (clips for fine-tuning)")
    ap.add_argument("--save-clips", default="", help="comma-separated groups whose uint8 crop clips (16,224,224) and token mask fractions are saved to <out>/clips for fine-tuning")
    a = ap.parse_args(); out = Path(a.out); (out / "crop").mkdir(parents=True, exist_ok=True); keep = [g for g in a.save_clips.split(",") if g]
    if keep: (out / "clips").mkdir(exist_ok=True)
    seg = load_members([int(i) for i in a.members.split(",")], a.ckpt_dir, a.device); ej = None if a.clips_only else load_echojepa(a.echojepa, a.device)
    groups = {g: GROUPS[g] for g in keep} if a.clips_only else GROUPS
    vids = pd.read_parquet(a.videos).reset_index(drop=True).iloc[a.shard::a.nshards]; t0 = time.time()
    if a.reverse: vids = vids.iloc[::-1]
    mean, std = MEAN.to(a.device), STD.to(a.device)
    vv = pd.read_parquet(VASO, columns=["FileName", "main_structure_name", "contrast_agent_class"]).drop_duplicates("FileName").set_index("FileName")
    for n, r in enumerate(vids.itertuples()):
        stem = Path(r.FileName).name.replace(".dcm.avi", ""); f = out / "crop" / f"{stem}.npz"; tf = Path(a.tok) / "tok" / f"{stem}.npz"
        mark = out / "crop" / f"{stem}.started"
        if f.exists() or mark.exists() or not tf.exists(): continue
        mark.touch()
        try:
            fr = read_avi(r.FileName); idx = np.load(tf)["clip_idx"]; clip = fr[idx]; h, w = clip.shape[-2:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lab = torch.stack([m(to_batch(clip, a.device)).float() for m in seg]).mean(0)[:, :, :h, :w].argmax(1)  # (T,H,W)
            x = torch.from_numpy(clip).float().to(a.device) / 255.0; res = {}; clips = {}
            struct = vv.main_structure_name.get(r.FileName); contrast = vv.contrast_agent_class.get(r.FileName, 1)
            for g, cls in groups.items():
                if contrast == 0 or (struct is not None and struct not in ALLOWED[g]): continue
                m = torch.isin(lab, torch.tensor(cls, device=a.device))
                if m.sum() < MIN_PIX: continue
                m = torch.from_numpy(clean_mask(m.cpu().numpy())).to(a.device)
                if m.sum() < MIN_PIX: continue
                if a.track:
                    tl, side = track_boxes(m.cpu().numpy(), h, w)
                    xs_ = torch.stack([x[t, y:y + side, xx:xx + side] for t, (y, xx) in enumerate(tl)]); ms_ = torch.stack([m[t, y:y + side, xx:xx + side] for t, (y, xx) in enumerate(tl)])
                else:
                    y0, x0, side = box(m.any(0).cpu().numpy(), h, w); xs_, ms_ = x[:, y0:y0 + side, x0:x0 + side], m[:, y0:y0 + side, x0:x0 + side]
                R = a.out_res; xc_raw = F.interpolate(xs_[:, None], size=(R, R), mode="bilinear", align_corners=False)[:, 0].clamp(0, 1)
                frac = F.adaptive_avg_pool2d(ms_[:, None].float(), (R // P, R // P))  # (T,1,R/16,R/16)
                frac = frac.view(T // 2, 2, R // P, R // P).mean(1).reshape(-1)
                mass = frac.sum(); res[f"{g}_mass"] = np.float32(mass.item()); res[f"{g}_side"] = np.int32(side)
                if ej is not None:
                    xc = (xc_raw[None, None].repeat(1, 3, 1, 1, 1) - mean) / std
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        tok = ej(xc).float()[0]  # (1568,1024)
                    res[f"{g}_pooled"] = ((frac @ tok) / mass.clamp(min=1e-6)).half().cpu().numpy(); res[f"{g}_glob"] = tok.mean(0).half().cpu().numpy()
                if g in keep:
                    clips[f"{g}_clip"] = (xc_raw * 255).round().byte().cpu().numpy(); clips[f"{g}_frac"] = frac.half().cpu().numpy()
            np.savez(f, **res); mark.unlink()
            if clips: np.savez(out / "clips" / f"{stem}.npz", **clips)
        except Exception as e:
            print("error", stem, str(e)[:150], flush=True)
        if n % 500 == 0:
            print(f"shard {a.shard}: {n}/{len(vids)} {(time.time()-t0)/(n+1):.2f}s/video", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
