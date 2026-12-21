"""NEW arm warm start = v19 e2 with the 30 mask-decoder BODY tensors (token_proj, detail1/2, fuse1/2, out) replaced by
integrated_decoder_mixed_v2's. Everything else is v19 e2 byte for byte (encoder, heads, multilayer intermediate_proj and
intermediate_gate, physiology, args, epoch). CTL uses v19 e2's own file (no copy). prereg.md section 2.

python scripts/make_warmstart.py  -> warmstart/v19e2_decoder_mixed_v2.pt + warmstart/warmstart_check.json
"""
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
V19 = Path("/volume/DeepCoro/experiments/step3/integrated_v19_occluded_v16e2_run1/epoch_02.pt")
V1DEC = Path("/volume/DeepCoro/experiments/step3/integrated_decoder_mixed_v1/best.pt")
V2DEC = HERE.parent / "v4teacher_prep/integrated_decoder_mixed_v2/best.pt"
OUT = HERE / "warmstart/v19e2_decoder_mixed_v2.pt"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    OUT.parent.mkdir(exist_ok=True)
    ck = torch.load(V19, map_location="cpu", weights_only=False)
    v1 = torch.load(V1DEC, map_location="cpu", weights_only=False)["decoder"]
    d2 = torch.load(V2DEC, map_location="cpu", weights_only=False)
    v2 = d2["decoder"]
    sd = ck["state_dict"]
    assert set(v1) == set(v2) and len(v2) == 30
    # v19 e2's body must be mixed_v1's exactly (verified 2026-12-14); otherwise the swap is not the declared contrast
    assert all(torch.equal(sd["mask_decoder." + k], v1[k]) for k in v1), "v19 e2 decoder body is not mixed_v1"
    for k, v in v2.items():
        assert sd["mask_decoder." + k].shape == v.shape and sd["mask_decoder." + k].dtype == v.dtype
        sd["mask_decoder." + k] = v.clone()
    ck["lineage"] = dict(ck["lineage"], v4teacher_decoder_swap={
        "from": str(V19), "from_sha256": sha(V19), "decoder_body_from": str(V2DEC), "decoder_body_sha256": sha(V2DEC),
        "decoder_body_epoch": int(d2["epoch"]), "replaced_keys": sorted("mask_decoder." + k for k in v2),
        "kept_from_v16": "encoder, all heads, mask_decoder.intermediate_proj.*, mask_decoder.intermediate_gate",
        "teacher": d2["cache_metadata"].get("teacher_dir"), "utc": datetime.now(timezone.utc).isoformat()})
    torch.save(ck, OUT)
    # check: reload, every non-body tensor equals v19 e2
    a = torch.load(OUT, map_location="cpu", weights_only=False)["state_dict"]
    b = torch.load(V19, map_location="cpu", weights_only=False)["state_dict"]
    body = {"mask_decoder." + k for k in v2}
    diff = sorted(k for k in b if not torch.equal(a[k], b[k]))
    check = {"out": str(OUT), "out_sha256": sha(OUT), "n_tensors": len(b), "changed_keys": len(diff),
             "changed_keys_are_exactly_the_30_body_tensors": set(diff) == body or set(diff) <= body,
             "unchanged_body_tensors": sorted(body - set(diff)), "same_key_set": set(a) == set(b)}
    check["pass"] = bool(check["changed_keys_are_exactly_the_30_body_tensors"] and check["same_key_set"])
    (HERE / "warmstart/warmstart_check.json").write_text(json.dumps(check, indent=1)); print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
