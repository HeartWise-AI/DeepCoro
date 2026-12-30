"""One file for merged A crops-only: weights of merge_A_newmasks.pt (new mask decoder chooses the crops) + the old mask decoder as mask_decoder_views.* (weights the full views). No training. CPU only."""
import torch, hashlib
from pathlib import Path
G = Path("/volume/DeepCoro/experiments/step3/merge_v1"); O = G / "merge_A_crops_only.pt"; assert not O.exists()
n, a = [torch.load(G / f, map_location="cpu", weights_only=False) for f in ("merge_A_newmasks.pt", "merge_A.pt")]; N, A = n["state_dict"], a["state_dict"]; assert set(N) == set(A) and all(torch.equal(N[k], A[k]) for k in N if not k.startswith("mask_decoder."))
sd = {**N, **{"mask_decoder_views." + k[13:]: v.clone() for k, v in A.items() if k.startswith("mask_decoder.")}}; t = G / "merge_A_crops_only.tmp"
torch.save({**n, "state_dict": sd, "lineage": {**n["lineage"], "validated": False, "version": "merged A crops-only", "mask_decoder": "crops", "mask_decoder_views": "full views and mask size inputs"}}, t); t.rename(O); print("tensors", len(sd), "views decoder", sum(k.startswith("mask_decoder_views.") for k in sd), "sha256", hashlib.sha256(O.read_bytes()).hexdigest())
