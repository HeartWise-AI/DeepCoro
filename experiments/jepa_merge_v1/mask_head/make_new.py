"""merge_A with the refitted mask decoder body (30 tensors) and intermediate gate 0; every other tensor identical."""
import hashlib, torch
S = "/volume/DeepCoro/experiments/step3/merge_v1"; c = torch.load(f"{S}/merge_A.pt", map_location="cpu", weights_only=False); sd = c["state_dict"]; ref = {k: v.clone() for k, v in sd.items()}
body = torch.load(f"{S}/mask_head/run/best.pt", map_location="cpu", weights_only=False)["decoder"]; assert len(body) == 30, len(body)
for k, v in body.items(): q = f"mask_decoder.{k}"; assert sd[q].shape == v.shape; sd[q] = v.to(sd[q].dtype).clone()
sd["mask_decoder.intermediate_gate"] = torch.zeros_like(sd["mask_decoder.intermediate_gate"]); ch = [k for k in sd if not torch.equal(sd[k], ref[k])]; assert ch and all(k.startswith("mask_decoder.") for k in ch)
c["lineage"] = {**c["lineage"], "validated": False, "mask_decoder": "v24 recipe refitted on merged model A's encoder"}; f = f"{S}/merge_A_newmasks.pt"; torch.save(c, f); print("changed tensors", len(ch), "of", len(sd), "sha256", hashlib.sha256(open(f, "rb").read()).hexdigest()); print("MAKE_DONE")
