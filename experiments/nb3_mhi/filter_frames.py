"""Drop non-coronary / empty key frames before NB3 calls: production ensemble (experiments/frozen/v1) on each frame (CPU);
keep frames with >= MINPX coronary-segment pixels (ARCADE classes 1-25) at 512x512. Writes keep.csv (frame_id, coronary_px, keep)."""
import sys, glob, os, numpy as np, pandas as pd, torch
from PIL import Image
sys.path[:0] = ["/volume/DeepCoro"]
from deepcoro.models import choose_model, load_state_dict
from deepcoro.preprocessing import perform_segmentation_inference
D = sys.argv[1]; MINPX = int(sys.argv[2]) if len(sys.argv) > 2 else 3000; F = "/volume/DeepCoro/experiments/frozen/v1"
torch.set_num_threads(16); models = []
for d, a in (("m0_FPN", "FPN"), ("m1_DeepLabV3Plus", "DeepLabV3Plus"), ("m2_PAN", "PAN")):
    m = choose_model(a); m.load_state_dict(load_state_dict(f"{F}/{d}/best.pt")); models.append(m.eval())
rows = []
for f in sorted(glob.glob(f"{D}/frames/*.png")):
    x = np.array(Image.open(f).convert("L"), np.float32); lab = perform_segmentation_inference(models, x, "cpu")
    px = int(((lab >= 1) & (lab <= 25)).sum()); rows.append(dict(frame_id=os.path.basename(f)[:-4], coronary_px=px, keep=px >= MINPX))
df = pd.DataFrame(rows); df.to_csv(f"{D}/keep.csv", index=False); print(df.keep.sum(), "of", len(df), "kept;", df.coronary_px.describe().round(0).to_dict())
