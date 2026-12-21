"""Figure: what the encoder sees for distal LAD/LCX, full frame at 224 px vs the crops.py crop at 224 px."""
import sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, torch, cv2
from crops import GROUPS, MIN_PIX, box
from extract import load_members, read_avi, to_batch
from fit_heads import labels

dev = "cuda:0"; seg = load_members([0, 1, 2], "../frozen/v1", dev)
v = pd.read_parquet("val_videos.parquet"); L = labels(list(v.StudyInstanceUID.unique()))
rows = []
for s, grp in [("dist_lad", "dist_lad"), ("dist_lcx", "dist_lcx")]:
    uids = L.index[L[f"{s}_stenosis"].fillna(0) >= 70]
    for fn in v[v.StudyInstanceUID.isin(uids)].FileName:
        stem = Path(fn).name.replace(".dcm.avi", "")
        if Path(f"crop_v1_val/crop/{stem}.npz").exists() and f"{grp}_mass" in np.load(f"crop_v1_val/crop/{stem}.npz").files:
            rows.append((s, grp, fn, stem, float(L.loc[v[v.FileName == fn].StudyInstanceUID.iloc[0], f"{s}_stenosis"])))
        if sum(r[0] == s for r in rows) >= 3: break
fig, ax = plt.subplots(len(rows), 3, figsize=(11, 3.7 * len(rows)))
for i, (s, grp, fn, stem, sev) in enumerate(rows):
    fr = read_avi(fn); idx = np.load(f"tok_v1_val/tok/{stem}.npz")["clip_idx"]; clip = fr[idx]; h, w = clip.shape[-2:]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        lab = torch.stack([m(to_batch(clip, dev)).float() for m in seg]).mean(0)[:, :, :h, :w].argmax(1).cpu().numpy()
    m = np.isin(lab, GROUPS[grp]); k = int(np.argmax(m.reshape(len(m), -1).sum(1))); y0, x0, side = box(m.any(0), h, w)
    f = clip[k]; ov = np.dstack([f] * 3).astype(float) / 255; ov[m[k]] = 0.4 * ov[m[k]] + 0.6 * np.array([1, 0.2, 0.2])
    ax[i, 0].imshow(ov); ax[i, 0].add_patch(plt.Rectangle((x0, y0), side, side, fill=False, ec="yellow", lw=1.5))
    ax[i, 0].set_title(f"{s} reported {sev:.0f}% - mask + crop box", fontsize=9)
    ax[i, 1].imshow(cv2.resize(f, (224, 224), interpolation=cv2.INTER_AREA), cmap="gray"); ax[i, 1].set_title("full frame at 224 px (tokens.py)", fontsize=9)
    ax[i, 2].imshow(cv2.resize(f[y0:y0 + side, x0:x0 + side], (224, 224), interpolation=cv2.INTER_LINEAR), cmap="gray")
    ax[i, 2].set_title(f"crop {side}px -> 224 ({h / side:.1f}x zoom)", fontsize=9)
    for a_ in ax[i]: a_.axis("off")
fig.tight_layout(); fig.savefig("crops_examples.png", dpi=110); print("saved", len(rows))
if "--wandb" in sys.argv:
    import wandb
    run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step3-seg-aware", name="distal-crops-examples")
    run.log({"crops": wandb.Image("crops_examples.png")}); print(run.url); run.finish()
