"""Merged model A, new masks for the crops + old masks for the full views (prereg_mixed_masks.md). Validation only, no training. Workers share parts of 100 through lock files.
Usage: mixed.py check cuda:N | mixed.py run cuda:N"""
import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import copy, os, pickle, sys, time
import swap as X
from swap import np, pd, torch, T, G, O, K, amp, crop_fr, crop_tensor, specs_of, token_fractions, LESION_OUTPUTS, N_FRAMES, PATCH, VAL
P = O / "mixed_parts"; N = 100
def read(model, dec, a, clips, keys):
    dev = model.q.device; clips = [x.to(dev, torch.float32) for x in list(clips)[:a.max_views]]; full = torch.stack([torch.nn.functional.interpolate(x[:, None], (a.full_res,) * 2, mode="bilinear", align_corners=False)[:, 0] for x in clips]); pyr = model.encode_features(full); tok = pyr.final; grid = (N_FRAMES // 2, a.full_res // PATCH, a.full_res // PATCH); R, g = {}, model.groups; s = lambda x: x.detach().float().sigmoid().cpu().numpy(); f = lambda x: x.detach().float().cpu().numpy(); out = {}
    for m in "AN": p = dec[m](tok, full, grid, intermediate=pyr.intermediate).float().softmax(2); R[m] = dict(p=p, fr=token_fractions(p, grid), sp=specs_of(model, clips, p, a)[0], ct=None)
    for C, W, V, S in keys:
        sp = R[C]["sp"]
        if sp and R[C]["ct"] is None: R[C]["ct"] = model.encode(torch.stack([crop_tensor(clips[x.video], x.boxes, a.crop_res) for x in sp]))
        pred, feat, _ = model._pool_study(tok, R[V]["fr"], R[C]["ct"], crop_fr(model, clips, sp, R[W]["p"], a) if sp else None, sp); L = model.lesion_head(feat); off, st = model.lesion_pooler(tok); L = L + off.to(L.dtype); r = {}
        if model.dominance_head is not None: r["dominance_probability"] = model.dominance_head(feat).sigmoid()
        ss = R[S]["sp"]; par, hp, _, sc = model._occluded_inputs(feat, R[S]["fr"], ss, r); hc = torch.zeros(len(g), dtype=torch.bool, device=dev); hc[[x.group for x in ss]] = True; ph = model.physiology_head(feat[None], geometry=None, modality=None); o = {q: float(ph[q].float().reshape(-1)[0]) for q in ("ffr", "ifr", "ffr_logit", "ifr_logit")}
        for name, v in (("sev", f(pred[:, 0] * 100)), ("bin", f(pred[:, 1].sigmoid())), ("occluded", s(model.occluded_head(feat, par, hp, ~hc, sc))), *((f"lesion_{n}", s(L[i])) for i, n in enumerate(LESION_OUTPUTS))): o.update({f"{x}_{name}": float(y) for x, y in zip(g, v)})
        out[C + W + V + S] = o
    return out
def setup(dev):
    a, model = K.load(dev); sd = torch.load(G / "merge_A.pt", map_location="cpu", weights_only=False)["state_dict"]; cur = model.state_dict(); assert all(torch.equal(cur[k].cpu(), v) for k, v in sd.items() if not k.startswith("mask_decoder."))
    dec = {"N": model.mask_decoder, "A": copy.deepcopy(model.mask_decoder)}; dec["A"].load_state_dict({k[13:]: v for k, v in sd.items() if k.startswith("mask_decoder.")}, strict=True); dec["A"].eval(); return a, model, dec
def rows(a, model, dec, d, keys):
    data = T.StudyClips(d, model.groups, a.max_views, sampling=a.frame_sampling, side_lookup=T.side_lookup_for(a, model)); out = {}
    with torch.inference_mode(), amp(model.q.device):
        for s in T.make_loader(data, a, a.seed + 9000): out[str(s["uid"])] = read(model, dec, a, s["clips"], keys)
    return out
def val(): v = pd.read_parquet(VAL); v["uid"] = v.uid.astype(str); return v.reset_index(drop=True)
def check(dev):
    a, model, dec = setup(dev); w = pickle.load(open(O / "swap.pkl", "rb")); g = w["groups"]; v = val(); v = v[v.uid.isin(w["out"])].iloc[:6].reset_index(drop=True); t = time.time(); out = rows(a, model, dec, v, ["AAAA", "NNNN", "NNAA"]); print("seconds per study", round((time.time() - t) / len(v), 1)); bad = 0.
    for m, k in (("A", "AAAA"), ("N", "NNNN")):
        q = pd.read_parquet(G / f"{m}_full_predictions.parquet"); q.index = q.index.astype(str); p = pd.DataFrame({u: o[k] for u, o in out.items()}).T; D = float(np.nanmax(np.abs(p.to_numpy(float) - q.loc[p.index, p.columns].to_numpy(float)))); bad = max(bad, D); c = (p.astype(float) - q.loc[p.index, p.columns].astype(float)).abs().max(); print(k, "columns", p.shape[1], "largest difference from saved", D, c[c > 1e-3].round(4).to_dict())
    e = lambda x: 1 / (1 + np.exp(-x.astype(float)))
    for u, o in out.items():
        y, o = w["out"][u]["out"]["NNAA"], o["NNAA"]; bad = max(bad, *(float(np.abs(np.array([o[f"{x}_{c}"] for x in g]) - z).max()) for c, z in (("sev", y["sev"]), ("bin", torch.tensor(y["bin"]).bfloat16().sigmoid().float().numpy()), ("lesion_cto", e(y["cto"])), ("occluded", e(y["occ"])))))
    print("largest difference overall", bad); assert bad < 1e-3; print("MIXED_CHECK_OK")
def run(dev):
    P.mkdir(exist_ok=True); os.chmod(P, 0o700); a, model, dec = setup(dev); v = val(); assert len(v) == 4647; me = str(os.getpid())
    for i in range(0, len(v), N):
        f, l = P / f"{i:06d}.parquet", P / f"{i:06d}.lock"
        if f.exists(): continue
        try: fd = os.open(l, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, me.encode()); os.close(fd)
        except FileExistsError:
            try: os.kill(int(l.read_text()), 0); continue
            except (ProcessLookupError, ValueError): l.write_text(me)
        t = time.time(); o = rows(a, model, dec, v.iloc[i:i+N].reset_index(drop=True), ["NNAA"]); q = pd.DataFrame({u: x["NNAA"] for u, x in o.items()}).T.astype(float); q.index.name = "StudyInstanceUID"; assert list(q.index) == v.uid.iloc[i:i+N].tolist(); q.to_parquet(f"{f}.tmp"); os.replace(f"{f}.tmp", f); l.unlink(); print(i, len(q), round(time.time() - t), "s", dev, flush=True)
    print("MIXED_WORKER_DONE", dev, flush=True)
if __name__ == "__main__": {"check": check, "run": run}[sys.argv[1]](sys.argv[2])
