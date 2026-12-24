"""init_v24 = v23 epoch 3 with the new decoder body and intermediate gate 0 (prereg_v24 section 2); init_ctl = the same checkpoint, unchanged."""
import hashlib, json, torch
S3 = "/volume/DeepCoro/experiments/step3"; H = f"{S3}/v24_prep/decoder_v23e3_c310"; CK = f"{S3}/integrated_v23_run1/epoch_02.pt"; A = f"{S3}/v24v25_prep"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
assert json.load(open(f"{H}/gate_c.json"))["pass"]; c = torch.load(CK, map_location="cpu", weights_only=False); sd = c["state_dict"]; ref = {k: v.clone() for k, v in sd.items()}
body = torch.load(f"{H}/run/best.pt", map_location="cpu", weights_only=False)["decoder"]; assert len(body) == 30; print("payload keys", [k for k in c if k != "state_dict"])
for k, v in body.items(): q = f"mask_decoder.{k}"; assert sd[q].shape == v.shape; sd[q] = v.to(sd[q].dtype).clone()
sd["mask_decoder.intermediate_gate"] = torch.zeros_like(sd["mask_decoder.intermediate_gate"]); ch = [k for k in sd if not torch.equal(sd[k], ref[k])]; assert all(k.startswith("mask_decoder.") for k in ch); print("changed tensors", len(ch), "of", len(sd))
c["lineage"] = {**c["lineage"], "v24_init": {"from": CK, "from_sha256": sha(CK), "decoder": f"{H}/run/best.pt", "decoder_sha256": sha(f"{H}/run/best.pt"), "teacher": "names40_A3 + side branches from retrained310_s0-2 (average)"}}; torch.save(c, f"{H}/init_v24.pt")
json.dump({"checkpoint": f"{H}/init_v24.pt", "sha256": sha(f"{H}/init_v24.pt"), "mask_manifest": f"{H}/manifest.json", "start": "v23 epoch 3"}, open(f"{A}/init_v24.json", "w"), indent=1)
json.dump({"checkpoint": CK, "sha256": sha(CK), "start": "v23 epoch 3"}, open(f"{A}/init_ctl.json", "w"), indent=1); print("INIT_DONE")
