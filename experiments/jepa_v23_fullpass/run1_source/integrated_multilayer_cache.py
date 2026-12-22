"""Convert an audited v1 pixel-label cache into a genuine multilayer v2 cache.

Pixels, human/pseudo labels, actual soft teacher probabilities and agreement
are copied unchanged. Only spatial features are re-encoded, in one encoder call
per repeated image. No teacher model is loaded here. V1 caches are never edited.

Example (only after GPU allocation):
  python integrated_multilayer_cache.py --source-manifest integrated_mixed_cache_v1/manifest.json --out integrated_multilayer_cache_v2 --device cuda:3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from integrated_cache import autocast, build_encoder, memory_limit, write_manifest
from integrated_data import CachedMasks, sha256_file
from integrated_model import N_FRAMES, load_encoder, normalize_clip
from integrated_multilayer import (
    CACHE_SCHEMA, DEFAULT_LAYERS, encoder_spatial_pyramid, feature_fingerprint,
    feature_spec, validate_feature_metadata,
)


class CachedMultiLayerMasks(CachedMasks):
    """Packed features (final, selected blocks) plus the unchanged v1 labels."""
    def __init__(self, manifest, split, augment=False, limit=0, expected_layers=None):
        super().__init__(manifest, split, augment=augment, limit=limit)
        self.spec = validate_feature_metadata(self.metadata, expected_layers)
        self.feature_order = tuple(self.spec["feature_order"])
        self.layers = tuple(self.spec["block_indices_zero_based"])
        self.expected_shape = (int(np.prod(self.spec["grid"])), self.spec["encoder"]["embed_dim"])

    def __getitem__(self, i):
        if self.rows[i].get("feature_fingerprint") != self.metadata["feature_fingerprint"]:
            raise ValueError("Cache sample and manifest feature fingerprints disagree")
        item = super().__getitem__(i)
        path = Path(self.rows[i]["cache"])
        path = path if path.is_absolute() else self.root / path
        with np.load(path) as z:
            missing = set(self.feature_order)-set(z.files)
            if missing:
                raise ValueError(f"V2 cache missing named spatial features: {sorted(missing)}")
            if any(z[k].dtype != np.float16 for k in self.feature_order):
                raise ValueError("Spatial cache feature dtype disagrees with float16 storage schema")
            features = [torch.from_numpy(z[k].astype(np.float32)) for k in self.feature_order]
        if any(tuple(x.shape) != self.expected_shape for x in features):
            raise ValueError("Cached spatial feature shape disagrees with its fingerprinted grid/embedding")
        if any(not torch.isfinite(x).all() for x in features):
            raise ValueError("Nonfinite spatial tokens in multilayer cache")
        item["tokens"] = torch.stack(features)
        return item


@torch.inference_mode()
def encode_cached_image(encoder, image, device, block_indices):
    x = torch.from_numpy(image).to(device=device, dtype=torch.float32)/255
    x = x[None, None].expand(1, N_FRAMES, -1, -1)
    with autocast(device):
        features = encoder_spatial_pyramid(encoder, normalize_clip(x), block_indices)
    features = features.temporal_mean(N_FRAMES//2)
    return {"tokens": features.final[0].half().cpu().numpy(),
            **{f"tokens_block_{index:03d}": value[0].half().cpu().numpy()
               for index, value in zip(features.block_indices, features.intermediate)}}


def convert_cache(args):
    source_path = Path(args.source_manifest).resolve()
    source = json.loads(source_path.read_text())
    if source.get("cache_schema") == CACHE_SCHEMA:
        raise ValueError("Source is already multilayer; use its manifest directly")
    out = Path(args.out).resolve()
    if out == source_path.parent:
        raise ValueError("V2 conversion must write a new directory; v1 caches are immutable")
    args.echojepa = args.echojepa or source["base_encoder"]
    if not args.encoder_bundle:
        args.encoder_init = args.encoder_init or source.get("encoder_init")
    args.res = source["resolution"]
    if args.encoder_bundle:
        if args.encoder_init:
            raise ValueError("Choose a complete --encoder-bundle or --encoder-init, not both")
        memory_limit(args.device, args.memory_gb)
        torch.set_num_threads(args.threads)
        bundle = torch.load(args.encoder_bundle, map_location="cpu", weights_only=False)
        encoder = load_encoder(None, "cpu")
        encoder.load_state_dict({k[4:]:v for k,v in bundle["state_dict"].items() if k.startswith("enc.")}, strict=True)
        encoder = encoder.to(args.device).eval()
        lineage = {"base_encoder_sha256": bundle["lineage"]["base_encoder_sha256"],
                   "encoder_init_sha256": bundle["lineage"].get("mil_init_sha256"),
                   "encoder_bundle_sha256": sha256_file(args.encoder_bundle),
                   "resolution": args.res, "temporal_mode": "repeated-image-mean"}
    else:
        encoder, lineage = build_encoder(args)
    for k in ("base_encoder_sha256", "encoder_init_sha256", "resolution", "temporal_mode"):
        if lineage.get(k) != source.get(k):
            raise ValueError(f"V2 encoder differs from source pixel/teacher cache lineage: {k}")
    layers = tuple(int(x) for x in args.layers.split(","))
    implementation = Path("/volume/EchoJEPA/src/models/vision_transformer.py")
    spec = feature_spec(block_indices=layers, encoder_depth=len(encoder.blocks),
                        embed_dim=encoder.embed_dim, resolution=args.res,
                        base_encoder_sha256=lineage["base_encoder_sha256"],
                        encoder_init_sha256=lineage["encoder_init_sha256"],
                        encoder_implementation_sha256=sha256_file(implementation),
                        encoder_bundle_sha256=lineage.get("encoder_bundle_sha256"),
                        compute_precision="cuda_autocast_bfloat16" if str(args.device).startswith("cuda") else "float32")
    metadata = {k:v for k,v in source.items() if k != "samples"}
    metadata.update(cache_schema=CACHE_SCHEMA, feature_spec=spec, feature_fingerprint=feature_fingerprint(spec),
                    parent_manifest=str(source_path), parent_manifest_sha256=sha256_file(source_path),
                    encoder_bundle=str(Path(args.encoder_bundle).resolve()) if args.encoder_bundle else None,
                    encoder_bundle_sha256=lineage.get("encoder_bundle_sha256"),
                    feature_compute_precision="CUDA autocast bfloat16 or CPU float32; temporal mean float32; stored float16")
    (out / "samples").mkdir(parents=True, exist_ok=True)
    target_manifest = out / "manifest.json"
    if target_manifest.exists():
        old = json.loads(target_manifest.read_text())
        validate_feature_metadata(old, layers)
        if old["feature_fingerprint"] != metadata["feature_fingerprint"] or old["parent_manifest_sha256"] != metadata["parent_manifest_sha256"]:
            raise ValueError("Cannot reuse a v2 output directory with another feature/source fingerprint")
    else:
        write_manifest(out, metadata, [])
    rows, encoded, reused, start = [], 0, 0, time.monotonic()
    samples = source["samples"][:args.limit] if args.limit else source["samples"]
    for source_row in samples:
        parent = Path(source_row["cache"])
        parent = parent if parent.is_absolute() else source_path.parent / parent
        parent_hash = sha256_file(parent)
        if source_row.get("cache_sha256") and source_row["cache_sha256"] != parent_hash:
            raise ValueError(f"Source pixel/teacher cache changed: {parent}")
        path = out / "samples" / f"{source_row['sample_id']}.npz"
        if not path.exists():
            with np.load(parent) as z:
                data = {k:z[k].copy() for k in z.files if not k.startswith("tokens")}
            data.update(encode_cached_image(encoder, data["image"], args.device, layers))
            temporary = path.with_suffix(".npz.tmp")
            with temporary.open("wb") as f:
                np.savez_compressed(f, **data)
            temporary.replace(path)
            encoded += 1
        else:
            reused += 1
        row = {**source_row, "cache": str(path.relative_to(out)), "cache_sha256": sha256_file(path),
               "parent_cache": str(parent.resolve()), "parent_cache_sha256": parent_hash,
               "feature_fingerprint": metadata["feature_fingerprint"]}
        rows.append(row)
        if len(rows) % 25 == 0:
            write_manifest(out, metadata, rows)
            print(f"multilayer {len(rows)}/{len(samples)}, {encoded} new, {reused} reused", flush=True)
    write_manifest(out, metadata, rows)
    stats = {"samples": len(rows), "encoded_this_attempt": encoded, "reused": reused,
             "seconds": time.monotonic()-start,
             "peak_cuda_gb": torch.cuda.max_memory_allocated(args.device)/1024**3 if str(args.device).startswith("cuda") else 0}
    (out / "cache_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--layers", default=",".join(map(str, DEFAULT_LAYERS)))
    p.add_argument("--echojepa")
    p.add_argument("--encoder-init")
    p.add_argument("--encoder-bundle", help="Selected complete joint model; re-encode pixels using its exact updated encoder")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--memory-gb", type=float, default=8)
    p.add_argument("--threads", type=int, default=4)
    convert_cache(p.parse_args())


if __name__ == "__main__":
    main()
