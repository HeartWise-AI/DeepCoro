"""Tokens of merged model A's encoder for v24's mask training set (images and teacher masks of decoder_v23e3_c310 unchanged)."""
import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import sys, json, os, hashlib, time, numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
S3 = "/volume/DeepCoro/experiments/step3"; sys.path.insert(0, S3); sys.path.append("/volume/EchoJEPA"); torch.set_num_threads(2)
from integrated_cache import load_encoder, normalize_clip, autocast, memory_limit
D = sys.argv[1]; memory_limit(D, 8); H = f"{S3}/merge_v1/mask_head"; CK = f"{S3}/merge_v1/merge_A.pt"; SRC = f"{S3}/v24_prep/decoder_v23e3_c310/manifest.json"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
s = sha(CK); assert s == "4dd48330cb6c2ddd986255ecfa5b60a2f749b72613e517c1e406e23de61eda42"; sd = torch.load(CK, map_location="cpu", weights_only=False)["state_dict"]; ref = torch.load(f"{S3}/v24_prep/decoder_v23e3/encoder_v23e3.pt", map_location="cpu", weights_only=False)
e = {k[4:]: v.clone() for k, v in sd.items() if k.startswith("enc.")}; assert sorted(e) == sorted(ref), "encoder keys differ"; EP = f"{H}/encoder_mergeA.pt"; torch.save(e, EP); enc = load_encoder(EP, D).eval(); m = json.load(open(SRC)); R = m["samples"]; assert all(os.path.isabs(r["cache"]) for r in R)
@torch.no_grad()
def tok(ims, net):
    x = torch.from_numpy(np.stack(ims)).to(D).float() / 255; x = x[:, None].expand(-1, 16, -1, -1)
    with autocast(D): o = net(normalize_clip(x))
    return o.float().reshape(len(ims), 8, 196, -1).mean(1).half().cpu().numpy()
z = np.load(R[0]["cache"]); o = load_encoder(f"{S3}/v24_prep/decoder_v23e3/encoder_v23e3.pt", D).eval(); d = float(np.abs(tok([z["image"]], o)[0].astype(np.float32) - z["tokens"].astype(np.float32)).max()); print("check: v23 encoder against its cached tokens, max diff", d, flush=True); del o; torch.cuda.empty_cache(); assert d < .5
rd = lambda r: dict(np.load(r["cache"])); out = []; t0 = time.time()
def save(p, z, t): z["tokens"] = t; np.savez(p, **z)
with ThreadPoolExecutor(4) as ex:
    for b in range(0, len(R), 8):
        rs = R[b:b + 8]; Z = list(ex.map(rd, rs)); T = tok([q["image"] for q in Z], enc); ps = [f"{H}/samples/{b + i:05d}.npz" for i in range(len(rs))]; list(ex.map(save, ps, Z, T)); out += [{**{x: y for x, y in r.items() if x != "cache_sha256"}, "cache": p} for r, p in zip(rs, ps)]
        if b % 800 == 0: print(b, round(time.time() - t0), "s", flush=True)
m.update(samples=out, base_encoder=EP, base_encoder_sha256=sha(EP), v24_note=f"tokens from merged model A, checkpoint sha256 {s}; masks as decoder_v23e3_c310"); json.dump(m, open(f"{H}/manifest.json", "w")); os.chmod(f"{H}/manifest.json", 0o600); print("BUILD_DONE", len(out), flush=True)
