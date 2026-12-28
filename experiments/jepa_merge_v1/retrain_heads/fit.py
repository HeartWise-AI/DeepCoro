"""Refit the CTO, FFR/iFR and blocked artery output parts of merged A (new masks) on the saved inputs; plan_retrain_heads.md. Usage: fit.py cuda:N [smoke]
smoke: whatever parts exist, labels shuffled, nothing saved."""
import copy, json, sys
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent)); import cache as K
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from integrated_losses import focal_bce, imaged_targets, occluded_targets
from physiology_head import physiology_loss
dev = sys.argv[1]; smoke = len(sys.argv) > 2; O = K.O; d = pd.read_parquet(O / "rows.parquet", columns=["uid", "part", "diagnostic"]); fs = sorted((O / "parts").glob("*[0-9].npz")); assert smoke or len(fs) == -(-len(d) // K.N); assert smoke or not (O / "fit.json").exists(), "already fitted"
Z = [dict(np.load(f)) for f in fs]; X = {k: np.concatenate([z[k] for z in Z]) for k in Z[0]}; row = np.concatenate([np.arange(int(f.stem), int(f.stem) + len(z["uid"])) for f, z in zip(fs, Z)]); d = d.iloc[row].reset_index(drop=True); assert d.uid.astype(str).tolist() == X["uid"].tolist(); del Z
_, model = K.load(dev); G = list(model.groups); model.requires_grad_(False)
im = torch.stack([imaged_targets(G, torch.tensor([s for s, h in ((0, a), (1, b)) if h] or [-1]), torch.tensor(dm)) for (a, b), dm in zip(X["y_side"], X["y_dominance"])]).to(dev); C = {k: torch.tensor(v).to(dev) for k, v in X.items() if k != "uid"}
if smoke: g = torch.randperm(len(d), device=dev); [C.__setitem__(k, C[k][g]) for k in list(C) if k.startswith("y_")]
with torch.no_grad(): nf = model.lesion_head.norm(C["feat"])  # shared layer, frozen
class CTO(torch.nn.Module):
    def __init__(s):
        super().__init__(); L, P = model.lesion_head, model.lesion_pooler; s.w, s.b, s.seg, s.any, s.any_b = (torch.nn.Parameter(t.detach().clone().float()) for t in (L.weight[2], L.bias[2], P.segment[2], P.any[2], P.any_bias[2]))
    def forward(s, i): z = C["z"][i, 2]; return (nf[i] * s.w).sum(-1) + s.b + z @ s.seg.T, z @ s.any + s.any_b
class Occ(torch.nn.Module):
    def __init__(s): super().__init__(); s.h = copy.deepcopy(model.occluded_head).float().requires_grad_(True)
    def forward(s, i):
        h = s.h; x = C["feat"][i] + C["no_crop"][i][..., None] * h.no_crop; p = torch.where(C["has_parent"][i][..., None] > 0, C["parent"][i], h.root); e = torch.eye(h.ng, device=dev).expand(len(i), -1, -1)
        return h.mlp(torch.cat((h.self_norm(x), h.parent_norm(p), C["scalars"][i], e), -1))[..., 0] + h.bias
PH = ("ffr", "ifr", "ffr_logit", "ifr_logit"); bce = F.binary_cross_entropy_with_logits
def losses(m, i):  # summed over rows; every term and weight as in v19.2's training step
    (cl, cs), oc, ph = m["cto"](i), m["occ"](i), m["phys"](C["feat"][i]); t = {k: torch.zeros((), device=dev) for k in ("cto", "occ", "phys")}; tgt = occluded_targets(C["y_severity"][i])
    for j, r in enumerate(i.tolist()):
        y = C["y_lesion"][r, 2]; k = torch.isfinite(y); q = C["y_lesion_teacher"][r, 2]; kq = torch.isfinite(q); qs = C["y_lesion_study_teacher"][r, 2]
        if k.any(): t["cto"] = t["cto"] + 2 * bce(cl[j][k], y[k]) + bce(cs[j], y[k].max())
        if kq.any(): t["cto"] = t["cto"] + bce(cl[j][kq], q[kq].sigmoid())
        if torch.isfinite(qs): t["cto"] = t["cto"] + bce(cs[j], qs.sigmoid())
        t["cto"] = t["cto"] + .1 * torch.relu(cl[j].sigmoid() - oc[j].detach().sigmoid()).mean(); k = torch.isfinite(tgt[j]) & im[r]
        if k.any(): t["occ"] = t["occ"] + focal_bce(oc[j][k], tgt[j][k], 2.)
        o = {a: b[j:j+1] for a, b in ph.items()}; v = C["y_pressure"][r]; pt = C["y_pressure_teacher"][r]
        for a in (0, 1):
            if torch.isfinite(v[a]): t["phys"] = t["phys"] + .5 * physiology_loss(o, v[a:a+1], torch.tensor([a == 0], device=dev))
        if torch.isfinite(pt).all(): t["phys"] = t["phys"] + .5 * (bce(o["ffr_logit"], pt[2:3].sigmoid()) + bce(o["ifr_logit"], pt[3:4].sigmoid()) + 4 * (F.smooth_l1_loss(o["ffr"], pt[0:1], beta=.05) + F.smooth_l1_loss(o["ifr"], pt[1:2], beta=.05)))
    return t
def new(): return {"cto": CTO().to(dev), "occ": Occ().to(dev), "phys": copy.deepcopy(model.physiology_head).float().requires_grad_(True)}
@torch.no_grad()
def evaluate(m, idx): [x.eval() for x in m.values()]; s = [losses(m, idx[a:a+64]) for a in range(0, len(idx), 64)]; return {k: float(sum(x[k] for x in s)) / len(idx) for k in m}
@torch.no_grad()
def outputs(m, idx):
    [x.eval() for x in m.values()]; r = {k: [] for k in ("cto", "cto_study", "occ", "phys")}
    for a in range(0, len(idx), 256):
        i = idx[a:a+256]; cl, cs = m["cto"](i); r["cto"].append(cl); r["cto_study"].append(cs)
        with torch.autocast("cuda", dtype=torch.bfloat16):   # one row at a time, as the model runs (reduced precision rounds differently in batches)
            for j in i.split(1): r["occ"].append(m["occ"](j).float()); p = m["phys"](C["feat"][j]); r["phys"].append(torch.stack([p[k].float() for k in PH], 1))
    return {k: torch.cat(v).float().cpu().numpy() for k, v in r.items()}
if __name__ == "__main__":
    base = new(); every = torch.arange(len(d), device=dev); o = outputs(base, every); rep = {k: float(np.abs(o[k].reshape(len(d), -1) - X[k].reshape(len(d), -1)).mean()) for k in o}; print("rebuilt vs model, mean difference", rep, flush=True); assert max(rep.values()) < .001
    if smoke: fit, asd = every[:-60], every[-60:]
    else: fit, asd = (torch.tensor(np.flatnonzero(x), device=dev) for x in ((d.part == "fit").to_numpy(), ((d.part == "aside") & d.diagnostic).to_numpy()))
    res = {}
    for seed in (19, 20, 21)[:1 if smoke else 3]:
        torch.manual_seed(seed); m = new(); opt = {k: torch.optim.AdamW(v.parameters(), lr=1e-4, weight_decay=.01) for k, v in m.items()}; h = [evaluate(m, asd)]; best = {k: (h[0][k], 0, copy.deepcopy(v.state_dict())) for k, v in m.items()}
        for ep in range(1, 3 if smoke else 31):
            [x.train() for x in m.values()]
            for i in fit[torch.randperm(len(fit), device=dev)].split(8):
                if len(i) < 8: continue
                t = losses(m, i); sum(t.values()).div(8).backward()
                for k, v in m.items(): torch.nn.utils.clip_grad_norm_(v.parameters(), 1.); opt[k].step(); opt[k].zero_grad(set_to_none=True)
            e = evaluate(m, asd); h.append(e); print(seed, ep, {k: round(x, 4) for k, x in e.items()}, flush=True)
            for k in m:
                if e[k] < best[k][0]: best[k] = (e[k], ep, copy.deepcopy(m[k].state_dict()))
        res[seed] = dict(history=h, best={k: (b[0], b[1]) for k, b in best.items()}, total=sum(b[0] for b in best.values()), state={k: b[2] for k, b in best.items()}); print("SEED", seed, res[seed]["best"], flush=True)
    if smoke: print("SMOKE_DONE"); sys.exit()
    mid = sorted(res, key=lambda s: res[s]["total"])[1]; m = new(); [m[k].load_state_dict(res[mid]["state"][k]) for k in m]; va = np.flatnonzero((d.part == "val").to_numpy()); out = outputs(m, torch.tensor(va, device=dev)); torch.save(dict(seed=mid, state=res[mid]["state"]), O / "heads.pt")
    s = lambda x: 1 / (1 + np.exp(-x)); P = {f"{g}_lesion_cto": s(out["cto"][:, j]) for j, g in enumerate(G)}; P.update({f"{g}_occluded": s(out["occ"][:, j]) for j, g in enumerate(G)}); P["study_lesion_cto"] = s(out["cto_study"]); P.update({k: out["phys"][:, j] for j, k in enumerate(PH)})
    pd.DataFrame(P, index=pd.Index(d.uid.astype(str).to_numpy()[va], name="StudyInstanceUID")).to_parquet(O / "val_new_columns.parquet"); (O / "fit.json").write_text(json.dumps(dict(kept_seed=mid, rows_fit=len(fit), rows_aside=len(asd), rebuilt=rep, seeds={k: {a: b for a, b in v.items() if a != "state"} for k, v in res.items()}), indent=1)); print("FIT_DONE kept seed", mid, res[mid]["best"])
