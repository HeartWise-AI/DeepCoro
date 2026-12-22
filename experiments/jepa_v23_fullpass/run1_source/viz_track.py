"""Animated view of crop v3 tracking for one video: native frame with the cleaned group mask, the v2 clip box (one box
over all 16 frames) and the v3 per-frame tracked box, next to the 224 px tracked crop the model sees. Writes a GIF."""
import argparse
import numpy as np, pandas as pd, torch, imageio.v2 as imageio
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path
import torch.nn.functional as F
from crops import GROUPS, box, clean_mask, track_boxes
from extract import load_members, read_avi, to_batch

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True); ap.add_argument("--tok", default="tok_v1_test"); ap.add_argument("--group", default="dist_lad")
ap.add_argument("--out", default="track_demo.gif"); ap.add_argument("--device", default="cuda:0")
a = ap.parse_args(); dev = a.device
seg = load_members([0, 1, 2], "../frozen/v1", dev)
fr = read_avi(a.video); idx = np.load(f"{a.tok}/tok/{Path(a.video).name.replace('.dcm.avi', '')}.npz")["clip_idx"]; clip = fr[idx]; h, w = clip.shape[-2:]
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    lab = torch.stack([m(to_batch(clip, dev)).float() for m in seg]).mean(0)[:, :, :h, :w].argmax(1).cpu().numpy()
raw = np.isin(lab, GROUPS[a.group]); M = clean_mask(raw)
y0, x0, s2 = box(M.any(0), h, w); tl, s3 = track_boxes(M, h, w)
x = torch.from_numpy(clip).float() / 255
frames = []
for t in range(len(clip)):
    fig, ax = plt.subplots(1, 2, figsize=(11, 5.4), gridspec_kw={"width_ratios": [1.3, 1]})
    ax[0].imshow(clip[t], cmap="gray", vmin=0, vmax=255)
    ov = np.zeros((h, w, 4)); ov[raw[t] & ~M[t]] = (1, 0.2, 0.2, 0.6); ov[M[t]] = (0.1, 1, 0.3, 0.7); ax[0].imshow(ov)
    ax[0].add_patch(Rectangle((x0, y0), s2, s2, fill=False, ec="orange", lw=1.5, ls="--"))
    ax[0].add_patch(Rectangle((tl[t, 1], tl[t, 0]), s3, s3, fill=False, ec="cyan", lw=2))
    ax[0].set_title(f"frame {t+1}/16 | green: {a.group} mask kept, red: removed (catheter/flicker)\norange dashed: v2 box ({s2}px, fixed) | cyan: v3 tracked box ({s3}px)", fontsize=8)
    y, xx = tl[t]; crop = F.interpolate(x[t:t + 1, None, y:y + s3, xx:xx + s3], size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
    ax[1].imshow(crop, cmap="gray", vmin=0, vmax=1); ax[1].set_title(f"model input: tracked crop {s3}px -> 224px ({224 / s3:.2f}x)", fontsize=9)
    for b in ax: b.axis("off")
    fig.tight_layout(); fig.canvas.draw(); frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()); plt.close(fig)
imageio.mimsave(a.out, frames, duration=0.25, loop=0); print("saved", a.out, "v2 side", s2, "v3 side", s3)
