"""Log an ARCADE evaluation directory to W&B with overlays (best/worst distal Dice) and save PNGs."""
import sys
from pathlib import Path
import cv2, numpy as np, pandas as pd, wandb
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from viz import overlay, label, heat, panel
from common import DISTAL

d = Path(sys.argv[1]); name = sys.argv[2]; split = sys.argv[3] if len(sys.argv) > 3 else "test"
img_dir = Path("/media/data1/datasets/DeepCoro_CLIP/arcade/syntax") / split / "images"
summary = pd.read_csv(d / "summary.csv"); per = pd.read_csv(d / "per_image.csv")
png = d / "png"; png.mkdir(exist_ok=True)
run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step2-pseudolabels", name=name,
                 job_type="arcade-eval", config={"reference": f"ARCADE syntax {split}", "n_images": len(per)})
run.log({"arcade/summary": wandb.Table(dataframe=summary.round(4)),
         "arcade/vessel_dice": per.dice_vessel.mean(),
         **{f"arcade/dice_{k}": float(summary.dice_pooled[c]) for k, c in DISTAL.items()}})


def tile(stem):
    z = np.load(d / f"{stem}.npz"); g = cv2.imread(str(img_dir / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
    return panel([label(np.repeat(g[..., None], 3, -1), "image"), label(overlay(g, z["gt"]), "ARCADE manual"),
                  label(overlay(g, z["pred"]), "model"), label(heat(z["agree"] / 255), "ensemble agreement")])


images = []
for k, c in DISTAL.items():
    col = f"dice_{c}"; s = per.dropna(subset=[col]).sort_values(col)
    for tag, rows in [("worst", s.head(2)), ("best", s.tail(2))]:
        for r in rows.itertuples():
            stem = Path(r.image).stem; t = tile(stem)
            fn = png / f"{k}_{tag}_{stem}.png"; cv2.imwrite(str(fn), cv2.cvtColor(t, cv2.COLOR_RGB2BGR))
            images.append(wandb.Image(t, caption=f"{k} {tag} dice={getattr(r, col):.2f} img={stem}"))
run.log({"arcade/overlays": images}); print(run.url); run.finish()
