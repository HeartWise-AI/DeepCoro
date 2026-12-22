"""Snapshot immutable Python implementations and launch the authorized v2 run (or a declared follow-up variant).

Preparation is CPU-only. --launch starts one detached worker on the frozen
sources; --recover reuses the exact config/sources and committed resume state.
No completed run, source snapshot, bag inventory or sampled order is replaced.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
import torch

from experiment_protocol import load_canonical_cohort, write_json_atomic
from integrated_data import sha256_file
from integrated_model import ALL_SEGMENTS
from integrated_training_state import get_sampling_plan
from train_integrated_resumable import frozen_rows, verify_files, timi_plan_options

HERE = Path(__file__).resolve().parent
COHORT_SHA = "dae79cfa55bccc143f2cd136fec894ba02ad6793c3f15a46cf43d4823b16e648"


def snapshot_sources(out):
    target = out/"source"
    if target.exists():
        raise FileExistsError("A source snapshot already exists; recover its exact run instead of replacing it")
    target.mkdir()
    # Local imports all resolve inside this directory, including workers that
    # spawn several hours later. Copy actual source bytes rather than keeping
    # mutable dirty-worktree hashes as the only reconstruction evidence.
    for source in sorted(HERE.glob("*.py")):
        shutil.copy2(source, target/source.name)
    foundation = Path("/volume/EchoJEPA/src")
    for source in sorted(foundation.rglob("*.py")):
        destination = target/"echojepa"/"src"/source.relative_to(foundation)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    files = {str(p.relative_to(target)): sha256_file(p) for p in sorted(target.rglob("*.py"))}
    manifest = {"schema": "deepcoro.immutable_runtime_source.v1", "files": files,
                "import_policy": "execute snapshot runner with cwd=source and PYTHONPATH=source:source/echojepa; spawned workers use same immutable code",
                "original_step3_source": str(HERE), "original_echojepa_source": str(foundation)}
    write_json_atomic(target/"snapshot_manifest.json", manifest)
    return target, sha256_file(target/"snapshot_manifest.json")


def is_same_process(record):
    try:
        raw = Path(f"/proc/{record['pid']}/stat").read_text()
        rest = raw[raw.rfind(")")+2:].split()
        return rest[0] != "Z" and int(rest[19]) == record["start_ticks"]
    except (OSError, KeyError, ValueError):
        return False


def prepare(args):
    out = Path(args.out).resolve()
    config_path = out/"run_config.json"
    if config_path.exists():
        raise FileExistsError("The launch configuration is immutable; use --recover for this directory")
    readability = Path(args.readability_root).resolve()
    inventory = json.loads((readability/"manifest.json").read_text())
    if inventory.get("state") != "frozen" or inventory.get("unresolved_videos", -1) != 0:
        raise ValueError("Independent readability resolution must finish before launch preparation")
    cohort_path = Path(args.cohort_manifest).resolve()
    cohort = load_canonical_cohort(cohort_path, args.cohort_sha256)
    training = dict(out=str(out), checkpoint=str(Path(args.checkpoint).resolve()),
                    decoder_variant="multilayer_v2", multilayer_blocks="5,11,17", multilayer_decoder=None,
                    device="cuda:3", memory_gb=16, train_blocks=1, epochs=3, steps_per_epoch=3000,
                    study_batch_size=2, graph_view_budget=12, optimizer_studies=8,
                    activation_checkpointing=True, severity_loss="mae_ccc", ccc_weight=.1, binary_weight=.3,
                    train_mask_decoder=False, mask_manifest=str(Path(args.mask_manifest).resolve()),
                    mask_weight=.2, mask_every=4, lr=1e-4, encoder_lr=1e-6, head_lr=1e-4, decoder_lr=1e-4,
                    full_res=224, crop_res=224, max_views=12, crops_per_group=1, workers=4, threads=4,
                    positive_share=.5, positive_segments=None, post_share=0.0, procedure_weight=0.0, lesion_weight=0.0, lesion_pooler=False, lesion_study_weight=0.0, decoder_checkpointing=False, block_checkpoint_chunk=0, pressure_weight=0.0, postpci_share=0.0, anchor_weight=0.0, dominance_weight=0.0, pressure_distill_weight=0.0, lesion_distill_weight=0.0, stenosis_label_weight=False, postpci_onesided=False, frame_sampling="uniform16",
                    side_gating=False, side_source=None, cto_collateral=False, visibility_weight=0.0, negative_mask_weight=0.0, negative_mask_frame_stride=1, checkpoint_every=500, validation_part_size=100,
                    occluded_head=False, occluded_weight=0.0, occluded_focal_gamma=2.0, severity_loss_below_99_only=False,
                    cto_le_occluded_weight=0.0, occluded_oversample=1.0,
                    postpci_distill_weight=0.0, procedure_distill_weight=0.0,
                    segment_pooler=False, segment_pooler_trainable=False,
                    report_align_teacher=None, report_align_weight=0.0, loader_timeout=180,
                    timi_head=False, timi_weight=0.0, timi_labels=None, timi_slow_share=0.0,
                    patched_filter=True, soft_fallback_tau=None,
                    layer_decay=None, warmup_steps=0, cosine_floor=None,  # v22 (defaults = previous behaviour)
                    seed=args.seed, smoke=False, wandb=True)
    config = {"schema": "deepcoro.resumable_joint_study.v1", "training": training,
              "readability_root": str(readability), "cohort_manifest": str(cohort_path),
              "canonical_cohort_sha256": args.cohort_sha256}
    if args.overrides:
        variant = json.loads(Path(args.overrides).read_text())
        unknown = set(variant["overrides"]) - set(training)
        if unknown or not variant.get("name") or not args.exclude_studies:
            raise ValueError(f"Variant needs a name, known training keys and an exclusion ledger: {unknown}")
        training.update(variant["overrides"])
        config["authorized_variant"] = variant
    if args.exclude_studies:
        ledger = Path(args.exclude_studies).resolve()
        config["excluded_train_studies"] = {"path": str(ledger), "sha256": sha256_file(ledger)}
    train, val, counts = frozen_rows(config, cohort, ALL_SEGMENTS)
    out.mkdir(parents=True, exist_ok=True)
    plan_path = out/"sampled_study_order.json"
    plan = get_sampling_plan(plan_path, train, ALL_SEGMENTS, epochs=training["epochs"], visits_per_epoch=training["steps_per_epoch"],
                             positive_share=training["positive_share"], seed=args.seed,
                             positive_segments=training["positive_segments"], post_share=training["post_share"],
                             postpci_share=training.get("postpci_share", 0.0),
                             **({"occluded_oversample": training["occluded_oversample"]} if training["occluded_oversample"] != 1.0 else {}),
                             **timi_plan_options(training))
    config.update(sampling_plan=str(plan_path), sampling_plan_sha256=plan["plan_sha256"])
    # The corrected ARCADE association audit is an explicit launch prerequisite.
    arcade_audit = Path(args.arcade_audit).resolve()
    audit = json.loads(arcade_audit.read_text())
    if audit.get("cached_image_target_arrays_correct") is not True or audit.get("validation_samples_verified") != 200:
        raise ValueError("ARCADE cached image/target association audit has not passed all200validation records")
    bindings = {"canonical_cohort": cohort_path, "warm_start_bundle": Path(training["checkpoint"]),
                "mask_source_manifest": Path(training["mask_manifest"]), "sampled_study_order": plan_path,
                "readability_summary": readability/"manifest.json", "readability_inventory": readability/"inventory_resolved.parquet",
                "failed_video_inventory": readability/"failed_video_inventory.parquet", "arcade_cache_association_audit": arcade_audit}
    for split, source in audit.get("audit_sources", {}).items():
        if sha256_file(source["path"]) != source["sha256"]:
            raise ValueError("The complete ARCADE association audit bytes changed")
        bindings[f"arcade_{split}_association_evidence"] = Path(source["path"])
    for split in ("train", "val"):
        bindings.update({f"{split}_studies": readability/f"{split}_studies.parquet", f"{split}_bags": readability/f"{split}_bags.json"})
    if (training["side_gating"] or training["visibility_weight"] or training["negative_mask_weight"] or training["occluded_weight"]
            or training["segment_pooler"]):
        # v18: the run-side source (main_structure_name per FileName) is frozen with the run
        from integrated_data import VIDEO_SIDE_SOURCE
        training["side_source"] = str(Path(training["side_source"] or VIDEO_SIDE_SOURCE).resolve())
        bindings["video_side_source"] = Path(training["side_source"])
    if training["report_align_teacher"]:  # report_align_v1: the frozen CLIP teacher embeddings are bound with the run
        bindings["report_align_teacher"] = Path(training["report_align_teacher"])
    if training["timi_labels"]:  # timi_flow_v1 stage 1: the vessel TIMI label table is bound with the run
        training["timi_labels"] = str(Path(training["timi_labels"]).resolve())
        bindings["timi_labels"] = Path(training["timi_labels"])
    config["file_bindings"] = {name: {"path": str(path.resolve()), "sha256": sha256_file(path)} for name,path in bindings.items()}
    snapshot, source_sha = snapshot_sources(out)
    config.update(source_snapshot_sha256=source_sha, runtime_versions={"torch": torch.__version__, "numpy": np.__version__, "opencv": cv2.__version__})
    config["wandb_run_id"] = secrets.token_hex(4)
    write_json_atomic(config_path, config)
    support = []
    for split, table in (("train", train), ("val", val)):
        for group in ALL_SEGMENTS:
            labels = table[f"{group}_stenosis"].to_numpy(float)
            valid = np.isfinite(labels)
            support.append({"split": split, "segment": group, "observed": int(valid.sum()),
                            "positive_stenosis": int((labels[valid] > 0).sum()),
                            "positive_binary": int((labels[valid] >= (50 if group == "left_main" else 70)).sum())})
    pd.DataFrame(support).to_csv(out/"label_support.csv", index=False)
    write_json_atomic(out/"launch_preparation.json", {"state": "prepared", "cohort_counts": counts,
                      "training_budget": plan["declaration"], "source_snapshot_sha256": source_sha,
                      "run_config_sha256": sha256_file(config_path), "wandb_run_id": config["wandb_run_id"],
                      "arcade_audit_sha256": sha256_file(arcade_audit), "target_gates_claimed": False,
                      "ancestry_audit_complete": cohort.attrs["ancestry_audit_complete"], "teacher_patient_ancestry_verified": False})
    return config_path, config


def launch(config_path, config, recover=False):
    out = Path(config["training"]["out"])
    record_path = out/"process.json"
    if record_path.exists() and is_same_process(json.loads(record_path.read_text())):
        raise ValueError("The exact detached training process is already alive; never launch a duplicate")
    verify_files(config["file_bindings"])
    snapshot = out/"source"
    if sha256_file(snapshot/"snapshot_manifest.json") != config["source_snapshot_sha256"]:
        raise ValueError("Frozen source snapshot manifest changed")
    for relative, digest in json.loads((snapshot/"snapshot_manifest.json").read_text())["files"].items():
        if sha256_file(snapshot/relative) != digest:
            raise ValueError("Frozen runtime implementation bytes changed")
    command = [sys.executable, str(snapshot/"train_integrated_resumable.py"), "--config", str(config_path),
               "--resume", "required" if recover else "auto"]
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join((str(snapshot), str(snapshot/"echojepa"))),
                       PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                       PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    with (out/"training.log").open("a") as log:
        process = subprocess.Popen(command, cwd=snapshot, stdout=log, stderr=subprocess.STDOUT,
                                   env=environment, start_new_session=True)
    raw = Path(f"/proc/{process.pid}/stat").read_text()
    ticks = int(raw[raw.rfind(")")+2:].split()[19])
    record = {"pid": process.pid, "start_ticks": ticks, "command": command, "source_snapshot": str(snapshot),
              "source_snapshot_sha256": config["source_snapshot_sha256"], "config": str(config_path),
              "config_sha256": sha256_file(config_path), "log": str(out/"training.log"),
              "wandb_run_id": config["wandb_run_id"], "wandb_url": f"https://wandb.ai/mhi_ai/deepcoro-segmentation/runs/{config['wandb_run_id']}",
              "recovery": recover}
    if record_path.exists():
        history = out/"previous_processes.jsonl"
        with history.open("a") as stream:
            stream.write(json.dumps(json.loads(record_path.read_text()))+"\n")
    write_json_atomic(record_path, record)
    print(json.dumps(record, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--checkpoint", default=str(HERE/"integrated_bundle_mixed_v1/model.pt"))
    parser.add_argument("--mask-manifest", default=str(HERE/"integrated_mixed_cache_v1/manifest.json"))
    parser.add_argument("--cohort-manifest", default=str(HERE.parent/"cohorts/canonical_v1.parquet"))
    parser.add_argument("--cohort-sha256", default=COHORT_SHA)
    parser.add_argument("--readability-root", default=str(HERE.parent/"cohorts/raw_trainval_readable_cap12_v3"))
    parser.add_argument("--arcade-audit", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overrides", help="JSON {name, rationale, overrides:{training key: value}} for a declared follow-up variant")
    parser.add_argument("--exclude-studies", help="Parquet with StudyInstanceUID to drop from training (reserved reference studies)")
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--recover", action="store_true")
    args = parser.parse_args()
    if args.recover:
        config_path = Path(args.out).resolve()/"run_config.json"
        config = json.loads(config_path.read_text())
    else:
        config_path, config = prepare(args)
    if args.launch:
        launch(config_path, config, args.recover)
    else:
        print(json.dumps({"prepared_config": str(config_path), "launched": False}), flush=True)


if __name__ == "__main__":
    main()
