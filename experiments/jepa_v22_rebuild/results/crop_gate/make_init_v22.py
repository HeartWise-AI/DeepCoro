"""v22 starting checkpoint (prereg_v22.md section 1, approved by Robert 2026-12-16 ET): a multilayer_v2 bundle with
  enc.*            = EchoJEPA fine-tuned encoder (frozen/echojepa/ej_ft_ep15_encoder.pt), all 292 tensors, renamed enc.<key>
  mask_decoder.*   = body (30 tensors) = integrated_decoder_ej_v4teacher (the v4-teacher decoder recipe retrained from scratch on
                     EchoJEPA ej_ft_ep15 tokens; amendment 2026-12-16, see prereg_v22.md), frozen in training; intermediate
                     projections fresh and intermediate_gate = 0 (the trainer always learns these two, as in v21)
  base heads       = fresh constructor initialisation (seed 22): q, mask_w, type_emb, group_emb, head.*, att_*, view_proj.*
  optional heads   = absent; the trainer creates them with their designed initialisation (procedure, lesion, lesion pooler,
                     dominance, occluded, LAD FFR/iFR physiology)
No tensor from any v1-v21 head or encoder is copied. Writes init_v22.pt + init_v22_check.json.
Usage: python make_init_v22.py"""
import hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent; STEP3 = HERE.parent
SRC = STEP3 / "integrated_v21_NEW_run1/source"; sys.path[:0] = [str(SRC), str(SRC / "echojepa")]
from integrated_multilayer import MultiLayerStudyModel, BUNDLE_SCHEMA  # noqa: E402
from integrated_model import load_encoder  # noqa: E402

WARM = STEP3 / "v21_prep/warmstart/v19e2_decoder_mixed_v2.pt"
EJ = Path("/volume/DeepCoro/experiments/frozen/echojepa/ej_ft_ep15_encoder.pt")
DEC = HERE / "integrated_decoder_ej_v4teacher/best.pt"
OUT = HERE / "init_v22.pt"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()


def main():
    ck = torch.load(WARM, map_location="cpu", weights_only=False); assert ck["bundle_schema"] == BUNDLE_SCHEMA
    ej = torch.load(EJ, map_location="cpu", weights_only=False)
    dd = torch.load(DEC, map_location="cpu", weights_only=False); dec = dd["decoder"]; assert len(dec) == 30
    assert dd["cache_metadata"]["base_encoder_sha256"] == sha(EJ) and dd["cache_metadata"].get("encoder_init_sha256") is None
    torch.manual_seed(22)
    fresh = MultiLayerStudyModel(load_encoder(None, "cpu"), ck["groups"], 0, ck["decoder_width"], ck["block_indices_zero_based"])
    fs = fresh.state_dict(); old = ck["state_dict"]; sd = {}
    enc_keys = [k for k in fs if k.startswith("enc.")]
    assert sorted(k[4:] for k in enc_keys) == sorted(ej), "EchoJEPA encoder keys differ from the model encoder"
    for k, v in fs.items():
        if k.startswith("enc."):
            src = ej[k[4:]]; assert src.shape == v.shape, k; sd[k] = src.to(v.dtype).clone()
        elif k == "mask_decoder.intermediate_gate":
            sd[k] = torch.zeros_like(v)
        elif k.startswith("mask_decoder.intermediate_proj."):
            sd[k] = v.clone()  # fresh constructor initialisation
        elif k.startswith("mask_decoder."):
            body = dec[k[len("mask_decoder."):]]; assert body.shape == v.shape and body.dtype == v.dtype, k; sd[k] = body.clone()
        else:
            sd[k] = v.clone()
    payload = {k: ck[k] for k in ("groups", "decoder_width", "bundle_schema", "block_indices_zero_based")}
    payload.update(state_dict=sd, physiology=None, epoch=-1, completed_sampled_study_visits=0, bindings_sha256=None,
                   args={"note": "v22 init; training args come from the v22 run_config"},
                   lineage={**{k: v for k, v in ck["lineage"].items() if k in ("base_encoder", "base_encoder_sha256")},
                            "v22_init": {"encoder": str(EJ), "encoder_sha256": sha(EJ), "mask_decoder_body": str(DEC), "mask_decoder_body_sha256": sha(DEC),
                                         "mask_decoder_body_epoch": int(dd["epoch"]), "intermediate": "fresh, gate 0", "structure_from": str(WARM), "heads": "fresh (seed 22) / created by trainer",
                                         "utc": datetime.now(timezone.utc).isoformat()}})
    torch.save(payload, OUT)
    # check: reload through the trainer's own path; encoder == EchoJEPA, decoder == v21 NEW warm start, no other old tensor
    from integrated_multilayer import multilayer_model_from_payload
    m = multilayer_model_from_payload(torch.load(OUT, map_location="cpu", weights_only=False), train_blocks=0)
    ms = m.state_dict()
    enc_ok = all(torch.equal(ms["enc." + k], ej[k].to(ms["enc." + k].dtype)) for k in ej)
    dec_ok = (all(torch.equal(ms["mask_decoder." + k], dec[k]) for k in dec) and bool((ms["mask_decoder.intermediate_gate"] == 0).all())
              and not any(torch.equal(ms[k], old[k]) for k in ms if k.startswith("mask_decoder.intermediate_proj.") and k.endswith("weight")))
    copied_heads = sorted(k for k in ms if not k.startswith("enc.") and k in old and torch.equal(ms[k], old[k]) and ms[k].numel() > 1 and ms[k].abs().sum() > 0)
    optional = sorted({k.split(".")[0] for k in ms} & {"procedure_head", "lesion_head", "lesion_pooler", "dominance_head", "occluded_head", "physiology_head"})
    check = {"out": str(OUT), "out_sha256": sha(OUT), "encoder_equals_ej_ft_ep15": enc_ok, "decoder_body_equals_ej_decoder_gate_zero_fresh_proj": dec_ok,
             "head_tensors_equal_to_v19_chain": copied_heads, "optional_heads_present": optional, "n_tensors": len(ms)}
    check["pass"] = bool(enc_ok and dec_ok and not copied_heads and not optional)
    (HERE / "init_v22_check.json").write_text(json.dumps(check, indent=1)); print(json.dumps(check, indent=1))


if __name__ == "__main__":
    main()
