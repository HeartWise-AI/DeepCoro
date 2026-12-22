"""Cache frozen spatial EchoJEPA tokens and optional real soft teacher masks.

Examples (run from experiments/step3):
  python integrated_cache.py arcade --out integrated_arcade --device cuda:3
  python integrated_cache.py arcade --out integrated_arcade_smoke --limit 8 --splits train val --device cuda:3
  python integrated_cache.py pseudo --videos train_extra_videos.parquet --maps feats_v1_trainx --out integrated_mhi --with-teacher

Teacher ensembles run *only* in this offline training utility. Existing maps
contain argmax labels and agreement, not probabilities; KL requires explicitly
regenerating soft targets with --with-teacher. For a mixed manifest, use
``merge``; the trainer verifies all encoder fingerprints match.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from integrated_data import ARCADE_ROOT, arcade_records, read_arcade, sha256_file
from integrated_model import N_FRAMES, load_encoder, normalize_clip


def autocast(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if str(device).startswith("cuda") else nullcontext()


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def memory_limit(device, limit_gb):
    if str(device).startswith("cuda") and limit_gb:
        d = torch.device(device)
        total = torch.cuda.get_device_properties(d).total_memory
        torch.cuda.set_per_process_memory_fraction(min(limit_gb * 1024**3 / total, 1), d)


@torch.inference_mode()
def encode_image(encoder, image, device):
    # Repeated still images let a pretrained video encoder see the same image
    # under its original temporal context. Cache temporal-mean spatial tokens.
    x = torch.from_numpy(image).to(device=device, dtype=torch.float32) / 255
    x = x[None, None].expand(1, N_FRAMES, -1, -1)
    with autocast(device):
        tok = encoder(normalize_clip(x))
    gh, gw = image.shape[0] // 16, image.shape[1] // 16
    return tok.float().reshape(N_FRAMES // 2, gh * gw, -1).mean(0).half().cpu().numpy()


def build_encoder(args):
    memory_limit(args.device, args.memory_gb)
    torch.set_num_threads(args.threads)
    encoder = load_encoder(args.echojepa, args.device).eval()
    init_hash = None
    if args.encoder_init:
        sd = torch.load(args.encoder_init, map_location="cpu", weights_only=True)
        enc_sd = {k[4:]: v for k, v in sd.items() if k.startswith("enc.")}
        own = encoder.state_dict()
        unknown = set(enc_sd) - set(own)
        if unknown:
            raise ValueError(f"Unexpected encoder keys: {sorted(unknown)[:5]}")
        own.update(enc_sd)
        encoder.load_state_dict(own, strict=True)
        init_hash = sha256_file(args.encoder_init)
    return encoder, {
        "base_encoder": str(Path(args.echojepa).resolve()),
        "base_encoder_sha256": sha256_file(args.echojepa),
        "encoder_init": str(Path(args.encoder_init).resolve()) if args.encoder_init else None,
        "encoder_init_sha256": init_hash,
        "resolution": args.res, "temporal_mode": "repeated-image-mean",
        "git_commit": git_head(),
    }


def write_manifest(out, metadata, samples):
    path = out / "manifest.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({**metadata, "samples": samples}, indent=2))
    tmp.replace(path)


def check_existing_manifest(out, metadata):
    path = out / "manifest.json"
    if path.exists():
        old = json.loads(path.read_text())
        for key in ("base_encoder_sha256", "encoder_init_sha256", "resolution", "temporal_mode"):
            if old.get(key) != metadata.get(key):
                raise ValueError(f"Refusing to reuse a different cache lineage: {key}")
    else:
        write_manifest(out, metadata, [])


def cache_arcade(args):
    out = Path(args.out)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    encoder, meta = build_encoder(args)
    check_existing_manifest(out, meta)
    meta["arcade_root"] = str(Path(args.arcade_root).resolve())
    meta["annotations"] = {s: {"path": str((Path(args.arcade_root) / s / "annotations" / f"{s}.json").resolve()),
                                "sha256": sha256_file(Path(args.arcade_root) / s / "annotations" / f"{s}.json")}
                           for s in args.splits}
    rows, start = [], time.monotonic()
    for split in args.splits:
        records = arcade_records(args.arcade_root, split)
        if args.limit:
            records = records[:args.limit]
        for r in records:
            path = out / "samples" / f"{r['sample_id']}.npz"
            if not path.exists():
                image, target = read_arcade(r, args.res)
                tok = encode_image(encoder, image, args.device)
                np.savez_compressed(path, image=image, target=target, tokens=tok)
            rows.append(dict(source="arcade", split=split, sample_id=r["sample_id"], cache=str(path.relative_to(out)),
                             image_path=r["image_path"], image_sha256=sha256_file(r["image_path"]),
                             cache_sha256=sha256_file(path), target_kind="human"))
            if len(rows) % 25 == 0:
                write_manifest(out, meta, rows)
                print(f"cached {len(rows)} images, {(time.monotonic()-start)/len(rows):.3f} s/image", flush=True)
        write_manifest(out, meta, rows)
    stats = {"samples": len(rows), "seconds": time.monotonic() - start,
             "peak_cuda_gb": torch.cuda.max_memory_allocated(args.device) / 1024**3 if str(args.device).startswith("cuda") else 0}
    (out / "cache_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)


def cache_pseudo(args):
    out = Path(args.out)
    (out / "samples").mkdir(parents=True, exist_ok=True)
    videos = pd.read_parquet(args.videos)
    # Split comes from the authoritative patient/study report, never a folder
    # name. Only train rows may become pseudo-label training samples.
    from fit_heads import labels
    from fit_heads import P
    from experiment_protocol import known_patient_mask
    label_table = labels(list(videos.StudyInstanceUID.unique()))
    source = pd.read_parquet(P, columns=["FileName", "StudyInstanceUID", "status", "patient_id_anon", "Split"])
    canonical = source.drop_duplicates("StudyInstanceUID")
    canonical = canonical[known_patient_mask(canonical.patient_id_anon)].copy()
    canonical["patient_id_anon"] = canonical.patient_id_anon.astype(str).str.strip()
    split_counts = canonical.groupby("patient_id_anon").Split.nunique()
    overlap = set(split_counts[split_counts > 1].index)
    eligible = known_patient_mask(label_table.patient_id_anon)
    label_table = label_table[eligible].copy()
    label_table["patient_id_anon"] = label_table.patient_id_anon.astype(str).str.strip()
    label_table = label_table[~label_table.patient_id_anon.isin(overlap)]
    split_by_uid = label_table.Split.to_dict()
    diag_files = set(source.loc[source.status.eq("diagnostic"), "FileName"])
    videos = videos[videos.FileName.isin(diag_files)]
    stem_to_uid = dict(zip(videos.FileName.map(lambda p: Path(p).name.replace(".dcm.avi", "")), videos.StudyInstanceUID))
    encoder, meta = build_encoder(args)
    check_existing_manifest(out, meta)
    meta["cohort_audit"] = {"unknown_patient_studies_excluded": int((~eligible).sum()),
                            "global_cross_split_known_patients_excluded": len(overlap),
                            "diagnostic_videos_eligible": len(videos)}
    meta["video_manifest"] = {"path": str(Path(args.videos).resolve()), "sha256": sha256_file(args.videos)}
    seg = None
    if args.with_teacher:
        from extract import load_members
        seg = load_members([int(k) for k in args.members.split(",")], args.teacher_dir, args.device)
        meta["teacher_members"] = [int(k) for k in args.members.split(",")]
        meta["teacher_dir"] = str(Path(args.teacher_dir).resolve())
        teacher_checkpoints = [p for k in meta["teacher_members"] for p in sorted(Path(args.teacher_dir).glob(f"m{k}_*/best.pt"))]
        meta["teacher_checkpoints"] = [{"path": str(p.resolve()), "sha256": sha256_file(p)} for p in teacher_checkpoints]
    rows, start = [], time.monotonic()
    files = sorted((Path(args.maps) / "maps").glob("*.npz"))
    files = [f for f in files if split_by_uid.get(stem_to_uid.get(f.stem)) == "train"]
    by_study = {}
    for f in files:
        by_study.setdefault(stem_to_uid[f.stem], []).append(f)
    rng = np.random.default_rng(args.seed)
    studies = np.array(sorted(by_study), dtype=object)
    if args.study_limit and len(studies) > args.study_limit:
        diseased = [u for u in studies if any(float(label_table.at[u, f"{g}_stenosis"]) > 0
                                            for g in ("dist_lad", "dist_lcx", "pda", "posterolateral"))]
        n_enriched = min(len(diseased), args.study_limit // 2)
        enriched = list(rng.choice(diseased, n_enriched, replace=False)) if n_enriched else []
        remaining = sorted(set(studies) - set(enriched))
        studies = np.array(enriched + list(rng.choice(remaining, args.study_limit-len(enriched), replace=False)), dtype=object)
    rng.shuffle(studies)
    files = []
    for u in studies:
        choices = by_study[u]
        if args.videos_per_study:
            choices = list(rng.choice(choices, min(args.videos_per_study, len(choices)), replace=False))
        files.extend(choices)
    meta["sampling"] = {"candidate_train_studies": len(by_study), "selected_train_studies": len(studies),
                        "study_limit": args.study_limit, "videos_per_study": args.videos_per_study,
                        "seed": args.seed, "distal_enriched_when_limited": bool(args.study_limit and len(by_study) > args.study_limit)}
    videos_done = 0
    for f in files:
        uid = stem_to_uid.get(f.stem)
        if uid is None or split_by_uid.get(uid) != "train":
            continue
        with np.load(f) as z:
            images = z["img"]
            frame_indices = z["frame_idx"]
            target = z["lab"] if "lab" in z else z["pred"]
            agreement = z["agree"].astype(np.float32) / 255
        for fi in range(len(images)):
            sample_id = f"mhi_{f.stem}_{fi}"
            path = out / "samples" / f"{sample_id}.npz"
            if not path.exists():
                image = cv2.resize(images[fi], (args.res, args.res), interpolation=cv2.INTER_AREA)
                y = cv2.resize(target[fi], (args.res, args.res), interpolation=cv2.INTER_NEAREST)
                ag = cv2.resize(agreement[fi], (args.res, args.res), interpolation=cv2.INTER_AREA)
                tok = encode_image(encoder, image, args.device)
                data = dict(image=image, target=y, tokens=tok, agreement=ag.astype(np.float16))
                if seg:
                    from extract import to_batch
                    with torch.inference_mode(), autocast(args.device):
                        x = to_batch(images[fi:fi+1], args.device)
                        # Preserve the ensemble's mean-logit protocol while
                        # recording actual between-member agreement.
                        member_logits = torch.stack([m(x).float() for m in seg])
                        h, w = images[fi].shape
                        member_logits = member_logits[..., :h, :w]
                        mean = member_logits.mean(0)
                        lab = mean.argmax(1)
                        agree = (member_logits.argmax(2) == lab[None]).float().mean(0)
                        soft = F.interpolate(mean.softmax(1), (args.res, args.res), mode="area")[0]
                        ag = F.interpolate(agree[:, None], (args.res, args.res), mode="area")[0, 0]
                    data["teacher_prob"] = soft.half().cpu().numpy()
                    data["agreement"] = ag.half().cpu().numpy()
                    # Only soft KL supervises this sample when real soft masks
                    # are available; do not double count argmax pseudo labels.
                    data["target"] = np.full((args.res, args.res), -1, dtype=np.int16)
                np.savez_compressed(path, **data)
            rows.append(dict(source="mhi", split="train", sample_id=sample_id,
                             uid=str(uid), patient_id=str(label_table.at[uid, "patient_id_anon"]),
                             cache=str(path.relative_to(out)), target_kind="soft" if seg else "hard_pseudo",
                             source_map=str(f.resolve()), source_map_sha256=sha256_file(f),
                             source_frame_index=int(frame_indices[fi]), cache_sha256=sha256_file(path)))
        videos_done += 1
        if videos_done % 25 == 0:
            write_manifest(out, meta, rows)
            print(f"cached {videos_done} train videos / {len(rows)} frames, {(time.monotonic()-start)/videos_done:.3f} s/video", flush=True)
        if args.limit and videos_done >= args.limit:
            break
    write_manifest(out, meta, rows)
    stats = {"samples": len(rows), "videos": videos_done, "studies": len({r['uid'] for r in rows}),
             "seconds": time.monotonic()-start,
             "peak_cuda_gb": torch.cuda.max_memory_allocated(args.device) / 1024**3 if str(args.device).startswith("cuda") else 0}
    (out / "cache_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats), flush=True)


def merge_manifests(args):
    merged, fingerprint = [], None
    metadata = None
    source_metadata = []
    for f in args.manifests:
        p = Path(f).resolve()
        meta = json.loads(p.read_text())
        source_metadata.append({"manifest": str(p), "manifest_sha256": sha256_file(p),
                                "metadata": {k:v for k,v in meta.items() if k != "samples"}})
        fp = tuple(meta.get(k) for k in ("base_encoder_sha256", "encoder_init_sha256", "resolution", "temporal_mode"))
        if fingerprint is not None and fingerprint != fp:
            raise ValueError("Spatial token caches were produced by different encoders/resolutions")
        fingerprint, metadata = fp, meta
        for row in meta["samples"]:
            cache = Path(row["cache"])
            merged.append({**row, "cache": str(cache if cache.is_absolute() else p.parent / cache)})
    key = [(r["source"], r["sample_id"]) for r in merged]
    if len(set(key)) != len(key):
        raise ValueError("Duplicate cache sample IDs")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    metadata = {k: v for k, v in metadata.items() if k != "samples"}
    metadata["source_manifests"] = [str(Path(p).resolve()) for p in args.manifests]
    metadata["source_metadata"] = source_metadata
    write_manifest(out, metadata, merged)
    print(f"merged {len(merged)} samples", flush=True)


def audit_manifest(args):
    """Enrich/verify completed cache provenance without re-encoding images."""
    p = Path(args.manifest).resolve()
    metadata = json.loads(p.read_text())
    samples = metadata.pop("samples")
    hashes, image_splits = {}, {}
    for row in samples:
        cache = Path(row["cache"])
        cache = cache if cache.is_absolute() else p.parent / cache
        observed = sha256_file(cache)
        if row.get("cache_sha256") and row["cache_sha256"] != observed:
            raise ValueError(f"Cache content changed: {cache}")
        row["cache_sha256"] = observed
        if row["source"] == "arcade":
            image_id = row["sample_id"].rsplit("_", 1)[1]
            image_path = Path(args.arcade_root) / row["split"] / "images" / f"{image_id}.png"
            row["image_path"], row["image_sha256"] = str(image_path), sha256_file(image_path)
            image_splits.setdefault(row["image_sha256"], set()).add(row["split"])
            row["target_kind"] = "human"
        elif args.maps:
            stem, fi = row["sample_id"].removeprefix("mhi_").rsplit("_", 1)
            source = Path(args.maps) / "maps" / f"{stem}.npz"
            if source not in hashes:
                hashes[source] = sha256_file(source)
            row["source_map"], row["source_map_sha256"] = str(source.resolve()), hashes[source]
            with np.load(source) as z:
                row["source_frame_index"] = int(z["frame_idx"][int(fi)])
    repeated = [h for h, splits in image_splits.items() if len(splits) > 1]
    if repeated:
        raise ValueError(f"Exact duplicate ARCADE images cross supplied splits: {len(repeated)}")
    splits = sorted({r["split"] for r in samples if r["source"] == "arcade"})
    if splits:
        metadata["arcade_root"] = str(Path(args.arcade_root).resolve())
        metadata["annotations"] = {s: {"path": str((Path(args.arcade_root) / s / "annotations" / f"{s}.json").resolve()),
                                        "sha256": sha256_file(Path(args.arcade_root) / s / "annotations" / f"{s}.json")}
                                   for s in splits}
    if args.videos:
        metadata["video_manifest"] = {"path": str(Path(args.videos).resolve()), "sha256": sha256_file(args.videos)}
    metadata["completed_cache_audit_utc"] = datetime.now(timezone.utc).isoformat()
    metadata["exact_cross_split_image_duplicates"] = len(repeated)
    write_manifest(p.parent, metadata, samples)
    print(f"audited {len(samples)} cache hashes, {len(hashes)} MHI source hashes, {len(image_splits)} ARCADE image hashes", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("arcade", "pseudo"):
        a = sub.add_parser(name)
        a.add_argument("--out", required=True)
        a.add_argument("--echojepa", default="../frozen/echojepa/ej_ft_ep15_encoder.pt")
        a.add_argument("--encoder-init", help="MIL2 partial checkpoint; cache the SAME full/crop encoder")
        a.add_argument("--res", type=int, default=224)
        a.add_argument("--device", default="cuda:0")
        a.add_argument("--limit", type=int, default=0)
        a.add_argument("--memory-gb", type=float, default=8)
        a.add_argument("--threads", type=int, default=4)
    a = sub.choices["arcade"]
    a.add_argument("--arcade-root", default=str(ARCADE_ROOT))
    a.add_argument("--splits", nargs="+", default=["train", "val"])
    a = sub.choices["pseudo"]
    a.add_argument("--videos", required=True)
    a.add_argument("--maps", required=True)
    a.add_argument("--with-teacher", action="store_true")
    a.add_argument("--teacher-dir", default="../frozen/v1")
    a.add_argument("--members", default="0,1,2")
    a.add_argument("--study-limit", type=int, default=0)
    a.add_argument("--videos-per-study", type=int, default=1)
    a.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("merge")
    a.add_argument("--manifests", nargs="+", required=True)
    a.add_argument("--out", required=True)
    a = sub.add_parser("audit")
    a.add_argument("--manifest", required=True)
    a.add_argument("--maps")
    a.add_argument("--videos")
    a.add_argument("--arcade-root", default=str(ARCADE_ROOT))
    args = p.parse_args()
    if args.command == "arcade":
        cache_arcade(args)
    elif args.command == "pseudo":
        cache_pseudo(args)
    elif args.command == "merge":
        merge_manifests(args)
    else:
        audit_manifest(args)


if __name__ == "__main__":
    main()
