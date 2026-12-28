"""Four models' masks on the 300 public ARCADE test images (arcade_test.md). arcade_test.py cuda:N"""
import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import gc, json, sys; from pathlib import Path; from types import SimpleNamespace; import numpy as np, torch
S3 = "/volume/DeepCoro/experiments/step3"; O = Path(S3) / "mask_compare_20261228/arcade_test"; O.mkdir(mode=0o700, exist_ok=True); D = sys.argv[1]; assert D != "cuda:0"
R = f"{S3}/integrated_v19_occluded_v16e2_run1"; sys.path[:0] = [f"{R}/source", f"{S3}/v4teacher_prep/scripts"]; sys.path.append("/volume/EchoJEPA"); torch.set_num_threads(2); torch.cuda.set_per_process_memory_fraction(8 / 48, D)
from integrated_study import load_model; from integrated_data import read_arcade; import gate_crop_coverage as G
load = lambda s: [read_arcade(r, 224) for r in G.records(s)]
v = load("val"); z = np.load(f"{S3}/mask_compare_20261228/data.npz"); a = z["src"] == "arcade"; key = lambda x: x.tobytes(); ref = {key(np.round(i * 255).astype(np.uint8)): t for i, t in zip(z["image"][a], z["ref"][a])}
ok = sum(key(i) in ref and np.array_equal(ref[key(i)], t) for i, t in v); print("loader check on validation: identical image and label", ok, "of", len(v), flush=True); assert ok == len(v) == 200
T = load("test"); X = np.stack([i for i, _ in T]); Y = np.stack([t for _, t in T]); assert len(X) == 300, len(X); np.savez_compressed(O / "data.npz", image=X.astype(np.float32) / 255, ref=Y, src=np.array(["arcade"] * 300), skip=np.zeros(Y.shape, bool))
M = {"production": (R, f"{R}/epoch_02.pt"), "merged_A": (R, f"{S3}/merge_v1/merge_A.pt"), "merged_A_new": (R, f"{S3}/merge_v1/merge_A_newmasks.pt")}
for nm, (run, ck) in M.items():
    tr = json.load(open(f"{R}/run_config.json"))["training"]
    model, *_ = load_model(SimpleNamespace(**{**tr, "checkpoint": ck, "device": D})); model.eval(); Q = []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x in X.astype(np.float32) / 255: im = torch.from_numpy(x).to(D)[None, None]; tk = model.encode_features(im.expand(-1, 16, -1, -1)).temporal_mean(8).stacked(); Q.append(model.mask_decoder(tk, im, (1, 14, 14)).float().argmax(2)[0, 0].byte().cpu().numpy())
    np.save(O / f"pred_{nm}.npy", np.stack(Q)); print("PREDICT_DONE", nm, len(Q), flush=True); del model; gc.collect(); torch.cuda.empty_cache()
