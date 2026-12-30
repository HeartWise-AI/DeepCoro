"""Build merged checkpoints A and B (prereg_merge.md) from saved weights. CPU only."""
import json, torch
from pathlib import Path
S = Path("/volume/DeepCoro/experiments/step3"); O = S / "merge_v1"
P = {"v16": S/"integrated_v16_distill_run1/epoch_02.pt", "v17": S/"integrated_v17_labelrepair_run1/epoch_02.pt", "v19": S/"integrated_v19_occluded_v16e2_run1/epoch_02.pt", "v21ctl": S/"integrated_v21_CTL_run1/epoch_01.pt"}
R = {"A": ["v16", "v17", "v19"], "B": ["v16", "v19", "v21ctl"]}
D = {k: torch.load(p, map_location="cpu", weights_only=False) for k, p in P.items()}; base = D["v19"]
for r, ns in R.items():
    out = {}
    for k, v in base["state_dict"].items():
        T = [D[n]["state_dict"][k] for n in ns if k in D[n]["state_dict"]]
        out[k] = v.clone() if k.startswith("mask_decoder.") or not v.is_floating_point() else (sum(t.double() for t in T) / len(T)).to(v.dtype)
    ck = {**base, "state_dict": out, "lineage": {**base["lineage"], "validated": False, "merged_from": ns}}
    torch.save(ck, O / f"merge_{r}.pt"); d = sum(float(((out[k].float() - v.float())**2).sum()) for k, v in base["state_dict"].items()); n = sum(float((v.float()**2).sum()) for v in base["state_dict"].values())
    print(r, ns, "tensors", len(out), "finite", all(torch.isfinite(t).all() for t in out.values()), "distance from v19.2", round((d / n) ** .5, 5))
