"""Why do the new masks change CTO / blocked artery / pressure readings? Same encoder and heads, old (A) and new (N) mask decoder, one ingredient swapped at a time. Validation only, no training.
C = which crops (videos, boxes, how many); W = mask weighting inside the crop; V = mask weighting of the full views; S = mask size inputs of the blocked artery part.
Usage: swap.py plan | swap.py run cuda:N [LIMIT]"""
import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import copy, json, os, pickle, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; sys.dont_write_bytecode = True; sys.path.insert(0, str(H.parent / "retrain_heads"))
import cache as K
import numpy as np, pandas as pd, torch
T, G = K.T, K.G; O = G / "why_masks"
from integrated_model import SEGMENT_CLASSES, CropSpec, _tracked_boxes, crop_tensor, token_fractions, LESION_OUTPUTS, N_FRAMES, PATCH
from integrated_study import amp
VAL = "/volume/DeepCoro/experiments/cohorts/curated_v21/val_studies.parquet"
def plan():
    O.mkdir(exist_ok=True); os.chmod(O, 0o700); v = pd.read_parquet(VAL); v.index = v.uid.astype(str); g = [c[:-18] for c in v if c.endswith("_cto_lesion_target")]
    a, n = [pd.read_parquet(G / f"{m}_full_predictions.parquet").reindex(v.index)[[f"{x}_lesion_cto" for x in g]].to_numpy(float).max(1) for m in "AN"]; Y = v[[f"{x}_cto_lesion_target" for x in g]].to_numpy(float); pos = np.nanmax(Y, 1) > 0
    sure = pos | (a > .15) | (n > .15); rest = np.flatnonzero(~sure); pick = np.random.default_rng(28).choice(rest, 250, replace=False); w = np.zeros(len(v)); w[sure] = 1; w[pick] = len(rest) / 250
    d = v[w > 0].copy(); d["weight"] = w[w > 0]; d = d.sample(frac=1, random_state=28).reset_index(drop=True); d.to_parquet(O / "rows.parquet"); os.chmod(O / "rows.parquet", 0o600); print("studies", len(d), "with CTO", int(pos.sum()), "confident without CTO", int((sure & ~pos).sum()), "random", 250, "each counts", round(len(rest) / 250, 1))
def specs_of(model, clips, prob, a):
    lab = prob.argmax(2).cpu().numpy(); out = []
    for gi, g in enumerate(model.groups):
        c = []
        for vi, raw in enumerate(clips):
            m = np.isin(lab[vi], SEGMENT_CLASSES[g]); b = _tracked_boxes(m, tuple(raw.shape[-2:]), 200)
            if b is not None: c.append(CropSpec(vi, gi, torch.from_numpy(b).to(prob.device), float(m.sum())))
        out.extend(sorted(c, key=lambda s: -s.mass)[:a.crops_per_group])
    px = np.stack([[np.isin(lab[vi], SEGMENT_CLASSES[g]).sum() / N_FRAMES for vi in range(len(clips))] for g in model.groups]); return out, px
def crop_fr(model, clips, specs, prob, a):
    o = []
    for s in specs:
        h, w = clips[s.video].shape[-2:]; sc = s.boxes.new_tensor((a.full_res / h, a.full_res / w) * 2); p = prob[s.video, :, SEGMENT_CLASSES[model.groups[s.group]], :, :].sum(1)
        o.append(token_fractions(crop_tensor(p, s.boxes * sc, a.crop_res)[None, :, None], (N_FRAMES // 2, a.crop_res // PATCH, a.crop_res // PATCH))[0, :, 0])
    return torch.stack(o)
def study(model, dec, a, clips):
    dev = model.q.device; clips = [x.to(dev, torch.float32) for x in list(clips)[:a.max_views]]; full = torch.stack([torch.nn.functional.interpolate(x[:, None], (a.full_res,) * 2, mode="bilinear", align_corners=False)[:, 0] for x in clips]); pyr = model.encode_features(full); tok = pyr.final; grid = (N_FRAMES // 2, a.full_res // PATCH, a.full_res // PATCH); R = {}
    for m in "AN":
        p = dec[m](tok, full, grid, intermediate=pyr.intermediate).float().softmax(2); sp, px = specs_of(model, clips, p, a); R[m] = dict(p=p, fr=token_fractions(p, (N_FRAMES // 2, a.full_res // PATCH, a.full_res // PATCH)), sp=sp, px=px)
    nA = np.bincount([s.group for s in R["A"]["sp"]], minlength=len(model.groups)); k = np.zeros_like(nA); keep = []
    for i, s in enumerate(R["N"]["sp"]):
        if k[s.group] < nA[s.group]: keep.append(i)
        k[s.group] += 1
    for m in "AN": R[m]["ct"] = model.encode(torch.stack([crop_tensor(clips[s.video], s.boxes, a.crop_res) for s in R[m]["sp"]])) if R[m]["sp"] else None
    fw = {(c, w): crop_fr(model, clips, R[c]["sp"], R[w]["p"], a) if R[c]["sp"] else None for c in "AN" for w in "AN"}; res = {}
    def head(C, W, V, S, matched=False):
        sp, ct, cf = R[C]["sp"], R[C]["ct"], fw[C, W]
        if matched: sp = [sp[i] for i in keep]; ct, cf = (ct[keep], cf[keep]) if keep else (None, None)
        pred, feat, att = model._pool_study(tok, R[V]["fr"], ct, cf, sp); L = model.lesion_head(feat); off, _ = model.lesion_pooler(tok); L = L + off.to(L.dtype); r = {}
        if model.dominance_head is not None: r["dominance_probability"] = model.dominance_head(feat).sigmoid()
        ss = R[S]["sp"]; par, hp, _, sc = model._occluded_inputs(feat, R[S]["fr"], ss, r); hc = torch.zeros(len(model.groups), dtype=torch.bool, device=dev); hc[[s.group for s in ss]] = True
        ph = model.physiology_head(feat[None], geometry=None, modality=None); f = lambda x: x.detach().float().cpu().numpy().astype(np.float32)
        return dict(cto=f(L[LESION_OUTPUTS.index("cto")]), occ=f(model.occluded_head(feat, par, hp, ~hc, sc)), sev=f(pred[:, 0] * 100), bin=f(pred[:, 1]), phys=np.array([float(ph[q].float().reshape(-1)[0]) for q in ("ffr", "ifr", "ffr_logit", "ifr_logit")], np.float32), scal=f(sc), crop_att=np.array([float(x[:sum(s.group == gi for s in sp)].sum()) for gi, x in enumerate(att)], np.float32))
    for C in "AN":
        for W in "AN":
            for V in "AN": res[C + W + V + V] = head(C, W, V, V)
    res["AAAN"], res["NNNA"], res["matched"] = head(*"AAAN"), head(*"NNNA"), head(*"NNNN", matched=True)
    return dict(out=res, crops={m: [(s.video, s.group, s.mass, s.boxes.mean(0).cpu().numpy(), tuple(clips[s.video].shape[-2:])) for s in R[m]["sp"]] for m in "AN"}, px={m: R[m]["px"] for m in "AN"})
def run(dev, limit=None):
    d = pd.read_parquet(O / "rows.parquet"); d = d.iloc[:limit] if limit else d; a, model = K.load(dev); assert not model.v18_active() and not model.physiology_head.geometry_dim
    sd = torch.load(G / "merge_A.pt", map_location="cpu", weights_only=False)["state_dict"]; cur = model.state_dict(); assert all(torch.equal(cur[k].cpu(), v) for k, v in sd.items() if not k.startswith("mask_decoder.")), "models differ outside the mask part"
    dec = {"N": model.mask_decoder, "A": copy.deepcopy(model.mask_decoder)}; dec["A"].load_state_dict({k[13:]: v for k, v in sd.items() if k.startswith("mask_decoder.")}, strict=True); dec["A"].eval()
    data = T.StudyClips(d, model.groups, a.max_views, sampling=a.frame_sampling, side_lookup=T.side_lookup_for(a, model)); out, t = {}, time.time(); ref = {m: pd.read_parquet(G / f"{m}_full_predictions.parquet") for m in "AN"}; g = list(model.groups); worst = {"A": 0., "N": 0.}; f = O / ("smoke.pkl" if limit else "swap.pkl")
    with torch.inference_mode(), amp(dev):
        for i, s in enumerate(T.make_loader(data, a, a.seed + 9000)):
            r = study(model, dec, a, s["clips"]); out[str(s["uid"])] = r
            for m, k in (("A", "AAAA"), ("N", "NNNN")):
                q = ref[m].loc[str(s["uid"])]; worst[m] = max(worst[m], float(np.abs(1 / (1 + np.exp(-r["out"][k]["cto"].astype(float))) - q[[f"{x}_lesion_cto" for x in g]].to_numpy(float)).max()), float(np.abs(1 / (1 + np.exp(-r["out"][k]["occ"].astype(float))) - q[[f"{x}_occluded" for x in g]].to_numpy(float)).max()))
            if i % 50 == 0 or i + 1 == len(d): print(i + 1, "of", len(d), round(time.time() - t), "s; largest difference from saved predictions", {m: round(x, 6) for m, x in worst.items()}, flush=True); pickle.dump(dict(groups=g, out=out), open(f"{f}.tmp", "wb")); os.replace(f"{f}.tmp", f)
    print("SWAP_DONE", len(out), flush=True)
if __name__ == "__main__": plan() if sys.argv[1] == "plan" else run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
