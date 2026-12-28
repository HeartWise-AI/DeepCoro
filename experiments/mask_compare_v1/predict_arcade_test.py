"""Mask of one model on every image, through its own frozen source. predict.py NAME cuda:N"""
import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import sys, json, numpy as np, torch
from types import SimpleNamespace
S3 = "/volume/DeepCoro/experiments/step3"; O = f"{S3}/mask_compare_20261228/arcade_test"; nm, D = sys.argv[1:3]
RUN, CK = {"production": ("integrated_v19_occluded_v16e2_run1", "epoch_02.pt"), "merged_A": ("integrated_v19_occluded_v16e2_run1", f"{S3}/merge_v1/merge_A.pt"), "merged_A_new": ("integrated_v19_occluded_v16e2_run1", f"{S3}/merge_v1/merge_A_newmasks.pt"), "v24": ("integrated_v24_run1", "epoch_03.pt"), "comparison": ("integrated_v24v25_ctl_run1", "epoch_03.pt")}[nm]
sys.path[:0] = [f"{S3}/{RUN}/source"]; sys.path.append("/volume/EchoJEPA"); torch.set_num_threads(2); torch.cuda.set_per_process_memory_fraction(8 / 48, D)
from integrated_study import load_model
tr = json.load(open(f"{S3}/{RUN}/run_config.json"))["training"]; ck = CK if CK.startswith("/") else f"{S3}/{RUN}/{CK}"; model, *_ = load_model(SimpleNamespace(**{**tr, "checkpoint": ck, "device": D})); model.eval()
X = np.load(f"{O}/data.npz")["image"]; Q = []
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    for x in X:
        im = torch.from_numpy(x).to(D)[None, None]; tk = model.encode_features(im.expand(-1, 16, -1, -1)).temporal_mean(8).stacked(); Q.append(model.mask_decoder(tk, im, (1, 14, 14)).float().argmax(2)[0, 0].byte().cpu().numpy())
np.save(f"{O}/pred_{nm}.npy", np.stack(Q)); print("PREDICT_DONE", nm, len(Q))
