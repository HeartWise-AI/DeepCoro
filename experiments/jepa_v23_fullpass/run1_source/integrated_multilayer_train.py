"""Train a multilayer mask decoder on fingerprinted frozen spatial features.

Example, after an allocated v2 cache conversion:
  python integrated_multilayer_train.py --manifest integrated_multilayer_cache_v2/manifest.json --init-v1-decoder integrated_decoder_mixed_v1/best.pt --out integrated_multilayer_decoder_v2 --device cuda:3 --wandb

The loaded v1 baseline is evaluated and retained before continuation, so a v2
run cannot silently promote a worse continuation. Validation alone selects;
test is a separate explicit evaluation. This script does not change v1 files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from integrated_cache import memory_limit
from integrated_data import sha256_file
from integrated_model import DISTAL_CLASSES, segmentation_loss
from integrated_multilayer import DECODER_SCHEMA, MultiLayerTokenMaskDecoder
from integrated_multilayer_cache import CachedMultiLayerMasks
from integrated_train import collate_masks, evaluate, run_decoder, save_overlays

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--init-v1-decoder")
    source.add_argument("--init-bundle")
    source.add_argument("--checkpoint", help="A selected v2 decoder checkpoint")
    p.add_argument("--evaluate", choices=("val", "test"))
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--memory-gb", type=float, default=8)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--wandb", action="store_true")
    a = p.parse_args()
    if a.evaluate and not a.checkpoint:
        p.error("Separate evaluation requires a selected --checkpoint")
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    memory_limit(a.device, a.memory_gb)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    initial = a.checkpoint or a.init_v1_decoder or a.init_bundle
    if (out / "best.pt").resolve() == Path(initial).resolve():
        raise ValueError("Output must differ from the immutable initialization/checkpoint artifact")
    va = CachedMultiLayerMasks(a.manifest, a.evaluate or "val")
    spec, layers = va.spec, va.layers
    model = MultiLayerTokenMaskDecoder(spec["encoder"]["embed_dim"], a.width, layers).to(a.device)
    payload = torch.load(initial, map_location="cpu", weights_only=False)
    if a.checkpoint:
        if payload.get("decoder_schema") != DECODER_SCHEMA or payload["feature_fingerprint"] != va.metadata["feature_fingerprint"]:
            raise ValueError("Selected decoder and cache schema/fingerprint disagree")
        model.load_state_dict(payload["decoder"], strict=True)
    elif a.init_bundle:
        expected_bundle = spec["encoder"].get("bundle_sha256")
        if expected_bundle and expected_bundle != sha256_file(a.init_bundle):
            raise ValueError("The cache was encoded by a different full model bundle")
        parent_lineage = payload["lineage"]
        if parent_lineage["base_encoder_sha256"] != spec["encoder"]["base_sha256"] or parent_lineage.get("mil_init_sha256") != spec["encoder"].get("init_sha256"):
            raise ValueError("Bundle encoder ancestry differs from the cache encoder")
        if not expected_bundle and (parent_lineage.get("study_severity_loss") or parent_lineage.get("physiology_training")):
            raise ValueError("A fine-tuned encoder requires a cache fingerprinted to its exact full bundle")
        state = {k[len("mask_decoder."):]:v for k,v in payload["state_dict"].items() if k.startswith("mask_decoder.")}
        if "intermediate_gate" in state:
            model.load_state_dict(state, strict=True)
        else:
            model.import_v1(state)
    else:
        if spec["encoder"].get("bundle_sha256"):
            raise ValueError("A cache from a fine-tuned full model requires --init-bundle for exact encoder lineage")
        old = payload["cache_metadata"]
        if old["base_encoder_sha256"] != spec["encoder"]["base_sha256"] or old.get("encoder_init_sha256") != spec["encoder"]["init_sha256"]:
            raise ValueError("V1 decoder and v2 encoder cache have different checkpoint lineage")
        model.import_v1(payload["decoder"])
    loader = DataLoader(va, batch_size=a.batch_size, num_workers=a.workers, collate_fn=collate_masks)
    run = None
    if a.wandb:
        import wandb
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step3-seg-aware", name=out.name,
                         job_type="multilayer-decoder", config=vars(a) | {"feature_spec": spec, "feature_fingerprint": va.metadata["feature_fingerprint"]})
        (out / "wandb_url.txt").write_text(run.url+"\n")
    baseline, _, _, examples = evaluate(model, loader, a.device)
    best, history = baseline["distal_mean_dice"], []
    if not np.isfinite(best):
        raise ValueError("Validation needs observed distal labels for checkpoint selection")
    metadata = {k:v for k,v in va.metadata.items() if k != "samples"}
    def save(epoch, score):
        state = {"decoder_schema": DECODER_SCHEMA, "decoder": model.state_dict(), "decoder_width": a.width,
                 "embed_dim": spec["encoder"]["embed_dim"], "block_indices_zero_based": list(layers),
                 "feature_fingerprint": va.metadata["feature_fingerprint"], "cache_metadata": metadata,
                 "init_path": str(Path(initial).resolve()), "init_sha256": sha256_file(initial),
                 "epoch": epoch, "best_val_distal_dice": score, "baseline_val_distal_dice": baseline["distal_mean_dice"], "args": vars(a)}
        temp = out / "best.pt.tmp"
        torch.save(state, temp)
        temp.replace(out / "best.pt")
    if not a.evaluate:
        save(-1, best)
        save_overlays(examples, out / "mask_overlays.png")
        tr = CachedMultiLayerMasks(a.manifest, "train", augment=True, expected_layers=layers)
        training = DataLoader(tr, batch_size=a.batch_size, shuffle=True, num_workers=a.workers,
                              collate_fn=collate_masks, persistent_workers=a.workers > 0)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        weights = torch.ones(26, device=a.device)
        weights[0], weights[list(DISTAL_CLASSES)] = .15, 3
        for epoch in range(a.epochs):
            model.train()
            start, losses = time.monotonic(), []
            for batch in training:
                logits = run_decoder(model, batch, a.device)
                teacher, agreement = batch["teacher_prob"], batch["agreement"]
                loss, _ = segmentation_loss(logits, batch["target"].to(a.device), weights,
                                             teacher.to(a.device) if teacher is not None else None,
                                             agreement.to(a.device) if agreement is not None else None,
                                             hard_weight=batch["hard_weight"].to(a.device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                losses.append(float(loss.detach()))
            values, _, _, examples = evaluate(model, loader, a.device)
            if values["distal_mean_dice"] > best:
                best = values["distal_mean_dice"]
                save(epoch, best)
                save_overlays(examples, out / "mask_overlays.png")
            log = {"epoch": epoch, "train/loss": float(np.mean(losses)), "seconds": time.monotonic()-start,
                   "val/baseline_distal_dice": baseline["distal_mean_dice"], "val/best_distal_dice": best,
                   **{f"val/{k}":v for k,v in values.items()},
                   **{f"gate/block_{i}":float(model.intermediate_gate[j].detach()) for j,i in enumerate(layers)}}
            history.append(log)
            pd.DataFrame(history).to_csv(out / "history.csv", index=False)
            if run:
                run.log(log)
            print(json.dumps(log), flush=True)
        selected = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(selected["decoder"], strict=True)
    values, dice, support, examples = evaluate(model, loader, a.device, crop_metrics=True)
    split = a.evaluate or "val"
    (out / f"{split}_metrics.json").write_text(json.dumps(values, indent=2))
    pd.DataFrame({"class": range(26), "dice": dice, "label_pixels": support}).to_csv(out / f"{split}_dice.csv", index=False)
    save_overlays(examples, out / f"{split}_mask_overlays.png")
    if run:
        import wandb
        run.log({f"{split}/masks": wandb.Image(str(out / f"{split}_mask_overlays.png")), **{f"{split}/{k}":v for k,v in values.items()}})
        run.finish()
    print(json.dumps(values), flush=True)


if __name__ == "__main__":
    main()
