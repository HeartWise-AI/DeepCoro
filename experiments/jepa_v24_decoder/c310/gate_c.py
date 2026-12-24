"""Gate C (prereg_v24 section 3), ARCADE VAL 200, in-model on the v23 epoch 3 encoder: v23's own decoder vs the new one (body swapped in, intermediate gate 0).
Pass: branch Dice delta >= .02 with interval above 0 AND distal delta >= -.02. Paired image bootstrap 2,000. gate_c.py DEVICE DECODER [LIMIT]"""
import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import sys, json, numpy as np, torch
from types import SimpleNamespace
S3 = "/volume/DeepCoro/experiments/step3"; H = f"{S3}/v24_prep/decoder_v23e3_c310"; D, DEC = sys.argv[1:3]; LIM = int(sys.argv[3]) if len(sys.argv) > 3 else 0
sys.path[:0] = [f"{S3}/integrated_v23_run1/source"]; sys.path.append("/volume/EchoJEPA"); torch.set_num_threads(2); torch.cuda.set_per_process_memory_fraction(14 / 48, D)
from integrated_study import load_model; from integrated_data import CachedMasks; from integrated_model import SEGMENT_CLASSES
tr = json.load(open(f"{S3}/integrated_v23_run1/run_config.json"))["training"]; model, _, _ = load_model(SimpleNamespace(**{**tr, "checkpoint": f"{S3}/integrated_v23_run1/epoch_02.pt", "device": D})); model.eval()
va = CachedMasks(f"{H}/manifest.json", "val"); n = LIM or len(va); G = [g for g in SEGMENT_CLASSES if g != "lvp"]; BR = ["D1", "D2", "om1", "om2", "bx", "pda", "posterolateral"]; DI = ["dist_lad", "dist_lcx", "dist_rca"]
@torch.inference_mode()
def dice():
    t = np.full((n, len(G)), np.nan)
    for i in range(n):
        s = va[i]; im = s["frames"].to(D)[None]
        with torch.autocast("cuda", dtype=torch.bfloat16): tk = model.encode_features(im.expand(-1, 16, -1, -1)).temporal_mean(8).stacked(); q = model.mask_decoder(tk, im, (1, 14, 14)).float().argmax(2)[0, 0].cpu().numpy()
        y = s["target"][0].numpy()
        for j, g in enumerate(G):
            u, c = np.isin(y, SEGMENT_CLASSES[g]), np.isin(q, SEGMENT_CLASSES[g])
            if u.any(): t[i, j] = 2 * (u & c).sum() / (u.sum() + c.sum())
    return t
T = {"own": dice()}; md = model.mask_decoder; st = md.state_dict(); body = torch.load(DEC, map_location="cpu", weights_only=False)["decoder"]; assert len(body) == 30 and set(body) <= set(st), set(body) - set(st)
print("own intermediate gate", st["intermediate_gate"].float().flatten().tolist()[:4]); st = {**st, **body, "intermediate_gate": torch.zeros_like(st["intermediate_gate"])}; md.load_state_dict(st, strict=True); T["new"] = dice()
b0 = torch.load(f"{S3}/v24_prep/decoder_v23e3/run/best.pt", map_location="cpu", weights_only=False)["decoder"]; md.load_state_dict({**st, **b0, "intermediate_gate": torch.zeros_like(st["intermediate_gate"])}, strict=True); T["names40"] = dice()
IX = np.random.default_rng(0).integers(0, n, (2000, n)); f = lambda t, gs: np.nanmean(np.nanmean(t[:, [G.index(g) for g in gs]], 0)); out = {"n": n, "decoder": DEC}
for k, gs in (("all17", G), ("branch", BR), ("distal", DI)):
    x = [f(T["new"][i], gs) - f(T["own"][i], gs) for i in IX]; out[k] = {"own": round(float(f(T["own"], gs)), 4), "new": round(float(f(T["new"], gs)), 4), "delta": [round(float(q), 4) for q in (f(T["new"], gs) - f(T["own"], gs), *np.nanpercentile(x, [2.5, 97.5]))]}
for k, gs in (("all17", G), ("branch", BR), ("distal", DI)):
    x = [f(T["new"][i], gs) - f(T["names40"][i], gs) for i in IX]; out[k]["names40"] = round(float(f(T["names40"], gs)), 4); out[k]["new_minus_names40"] = [round(float(q), 4) for q in (f(T["new"], gs) - f(T["names40"], gs), *np.nanpercentile(x, [2.5, 97.5]))]
out["per_segment"] = {g: {a: round(float(np.nanmean(T[a][:, j])), 3) for a in T} | {"n": int(np.isfinite(T["own"][:, j]).sum())} for j, g in enumerate(G)}
b, d = out["branch"]["delta"], out["distal"]["delta"]; out["pass"] = bool(b[0] >= .02 and b[1] > 0 and d[0] >= -.02); out["use_new_teacher"] = bool(out["pass"] and out["branch"]["new"] > out["branch"]["names40"]); print(json.dumps(out, indent=1)); LIM or json.dump(out, open(f"{H}/gate_c.json", "w"), indent=1)
