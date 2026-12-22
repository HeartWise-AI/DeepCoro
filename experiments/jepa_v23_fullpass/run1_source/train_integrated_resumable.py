"""Frozen-source, resumable all18 multilayer study adaptation.

The authorized budget is three sampled 3,000-study epochs, with an immutable
train-only enrichment/order plan. All raw validation bags are evaluated after
each epoch. Recovery restores model/optimizer/RNG at a completed optimizer
boundary; validation also commits independent, hash-checked prediction parts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

# The launcher copies the actual EchoJEPA implementation, not just its hashes.
# Spawned DataLoader workers inherit these immutable import roots.
SOURCE_ROOT = Path(__file__).resolve().parent
if (SOURCE_ROOT/"echojepa").is_dir():
    sys.path.insert(0, str(SOURCE_ROOT/"echojepa"))

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

from experiment_protocol import assert_patient_disjoint, load_canonical_cohort, write_json_atomic
from integrated_batching import ViewBoundedStudyBatch, mask_retention_loss
from integrated_cache import memory_limit
from integrated_data import CachedMasks, StudyClips, one_study, sha256_file, load_side_lookup, VIDEO_SIDE_SOURCE
from integrated_data import load_timi_lookup, timi_slow_flow_uids
from integrated_losses import v18_auxiliary, v19_auxiliary, OCCLUDED_LABEL, timi_auxiliary
from integrated_inputs import with_frozen_input_bags
from integrated_model import ALL_SEGMENTS, DISTAL_CLASSES, TIMI_VESSELS, enable_chunked_block_checkpointing
from integrated_prediction_manifest import write_complete_manifest
from integrated_study import amp, configure_study_training, load_model, measured_forward, metrics, save_model, study_mask_image
from integrated_training_state import AtomicTrainingState, get_sampling_plan, json_fingerprint


def verify_files(files):
    """Check immutable bytes; neither dirty-worktree paths nor mtimes suffice."""
    for name, item in files.items():
        if not Path(item["path"]).is_file() or sha256_file(item["path"]) != item["sha256"]:
            raise ValueError(f"Frozen source/data bytes changed: {name}")


def frozen_rows(config, cohort, groups):
    root = Path(config["readability_root"])
    audit = json.loads((root/"manifest.json").read_text())
    if audit["state"] != "frozen" or audit.get("unresolved_videos", -1) != 0:
        raise ValueError("Resolved shared readability inventory is not frozen or still has unresolved videos")
    if audit["canonical_cohort_sha256"] != cohort.attrs["sha256"]:
        raise ValueError("Readability inventory and canonical cohort differ")
    rows, counts = {}, {}
    for split in ("train", "val"):
        table = pd.read_parquet(root/f"{split}_studies.parquet")
        if table.uid.duplicated().any() or not table.Split.eq(split).all():
            raise ValueError("Frozen study labels have duplicate IDs or altered original splits")
        # Extra rows of a study (e.g. '<uid>::post' post-PCI rows) carry the study's cohort_uid for identity checks.
        cohort_key = table.cohort_uid if "cohort_uid" in table else table.uid
        if split == "val" and "cohort_uid" in table and not table.cohort_uid.eq(table.uid).all():
            raise ValueError("Validation must contain only original study rows")
        canonical = cohort.reindex(cohort_key)
        if (canonical.index.has_duplicates and "cohort_uid" not in table) or canonical[f"eligible_corrected_{split}"].isna().any() or not canonical[f"eligible_corrected_{split}"].all():
            raise ValueError("A frozen study is not eligible under the canonical policy")
        if table.patient_id_anon.astype(str).tolist() != canonical.canonical_patient_hash.astype(str).tolist():
            raise ValueError("Frozen study patient groups differ from the canonical hashes")
        empty = table.files.map(len).eq(0)
        counts[split] = {"fixed_studies": len(table), "all_empty_studies": int(empty.sum()),
                         "all_empty_study_uids": table.loc[empty, "uid"].tolist()}
        if split == "val" and empty.any():
            raise ValueError("All-empty validation study requires an explicit common-cohort revision")
        # All-empty training studies are reported explicitly, rather than
        # silently treating a report as an image example.
        table = table.loc[~empty].copy()
        excluded = config.get("excluded_train_studies")
        if split == "train" and excluded:
            if sha256_file(excluded["path"]) != excluded["sha256"]:
                raise ValueError("Declared training exclusion ledger changed")
            drop = set(pd.read_parquet(excluded["path"]).StudyInstanceUID.astype(str))
            hit = (table.cohort_uid if "cohort_uid" in table else table.uid).astype(str).isin(drop)
            counts[split]["excluded_reserved_studies"] = int(hit.sum())
            table = table.loc[~hit].copy()
        table, bag_audit = with_frozen_input_bags(table, root/f"{split}_bags.json", config["training"]["max_views"], cohort.attrs["sha256"])
        if not table.files.map(len).between(1, config["training"]["max_views"]).all():
            raise ValueError("Frozen bag exceeds the declared max-view protocol")
        missing = [f"{g}_stenosis" for g in groups if f"{g}_stenosis" not in table]
        if missing:
            raise ValueError(f"Missing anatomical target columns: {missing}")
        counts[split].update(studies=len(table), patients=int(table.patient_id_anon.nunique()),
                             videos=int(table.files.map(len).sum()), frozen_bags=bag_audit)
        rows[split] = table.reset_index(drop=True)
    assert_patient_disjoint(*(d.set_index("uid") for d in rows.values()))
    return rows["train"], rows["val"], counts


def timi_plan_options(training):
    """timi_flow_v1 stage 1 sampling-plan options ({} when timi_slow_share is 0 or absent: the pre-TIMI plan, same draws)."""
    share = float(training.get("timi_slow_share") or 0.0)
    if not share:
        return {}
    if not training.get("timi_labels"):
        raise ValueError("timi_slow_share needs timi_labels")
    return {"timi_slow_share": share, "timi_slow_uids": timi_slow_flow_uids(load_timi_lookup(training["timi_labels"]))}


def check_authorized_configuration(config, args):
    """The original sampled v2 run, or an explicitly declared follow-up variant with an exclusion ledger."""
    variant = config.get("authorized_variant")
    if variant:
        # Explicitly declared follow-up variant: every override must equal the frozen training values.
        if any(config["training"].get(k) != v for k, v in variant["overrides"].items()) or not config.get("excluded_train_studies"):
            raise ValueError("Training configuration differs from its declared authorized variant")
    elif not args.smoke and (args.epochs != 3 or args.steps_per_epoch != 3000 or args.train_blocks != 1
                           or args.decoder_variant != "multilayer_v2" or args.max_views != 12
                           or args.memory_gb > 16 or args.device != "cuda:3"):
        raise ValueError("Configuration exceeds or differs from the authorized sampled v2 run")


_SIDE_LOOKUPS = {}


def side_lookup_for(args, model=None):
    """v18: FileName -> run side, only when a side-dependent option is on (None otherwise = the pre-v18 data path)."""
    if not (getattr(args, "side_gating", False) or getattr(args, "visibility_weight", 0) or getattr(args, "negative_mask_weight", 0)
            or getattr(args, "occluded_weight", 0)  # v19 A: imaged-segment accounting of the occluded loss needs run sides
            or getattr(args, "segment_pooler", False)  # segment_token_pooler_v1: run-side key embedding
            or (model is not None and getattr(model, "side_gating", False))):
        return None
    path = getattr(args, "side_source", None) or VIDEO_SIDE_SOURCE
    if path not in _SIDE_LOOKUPS:
        _SIDE_LOOKUPS[path] = load_side_lookup(path)
    return _SIDE_LOOKUPS[path]


def worker_init(_):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def make_loader(dataset, args, seed):
    options = dict(batch_size=1, collate_fn=one_study, num_workers=args.workers,
                   shuffle=False, generator=torch.Generator().manual_seed(seed), worker_init_fn=worker_init)
    if args.workers:
        # report_align_v1: loader_timeout is operational only (the pooler runs hit the 180 s default under host load)
        options.update(multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=1,
                       timeout=int(getattr(args, "loader_timeout", 180)))
    return DataLoader(dataset, **options)


def read_validation_parts(directory, expected_uids, signature):
    predictions, audits, cursor = [], [], 0
    for path in sorted(Path(directory).glob("part_*.json")):
        saved = json.loads(path.read_text())
        if saved["signature"] != signature or saved["start"] != cursor:
            raise ValueError("Validation recovery parts differ from frozen checkpoint/order/source bytes")
        p, a = path.parent/saved["predictions"], path.parent/saved["audit"]
        if sha256_file(p) != saved["predictions_sha256"] or sha256_file(a) != saved["audit_sha256"]:
            raise ValueError("Committed validation prediction part is corrupt")
        pred, audit = pd.read_parquet(p), pd.read_parquet(a)
        stop = saved["stop"]
        if pred.index.astype(str).tolist() != list(expected_uids[cursor:stop]) or audit.StudyInstanceUID.astype(str).tolist() != list(expected_uids[cursor:stop]):
            raise ValueError("Validation prediction part does not match its literal ordered studies")
        predictions.append(pred)
        audits.append(audit)
        cursor = stop
    return predictions, audits, cursor


@torch.inference_mode()
def resumable_validation(model, rows, args, directory, checkpoint_sha, bindings_sha, run=None, epoch=0):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    parts_dir = directory/"parts"
    parts_dir.mkdir(exist_ok=True)
    signature = json_fingerprint({"checkpoint_sha256": checkpoint_sha, "bindings_sha256": bindings_sha,
                                  "ordered_uids": rows.uid.astype(str).tolist()})
    pred_parts, audit_parts, cursor = read_validation_parts(parts_dir, rows.uid.astype(str).tolist(), signature)
    if cursor > len(rows):
        raise ValueError("Validation recovery extends beyond its frozen cohort")
    model.eval()
    pending_pred, pending_audit, part_start = [], [], cursor
    loader = make_loader(StudyClips(rows.iloc[cursor:], model.groups, args.max_views, sampling=getattr(args, "frame_sampling", "uniform16"),
                                    side_lookup=side_lookup_for(args, model)), args, args.seed+9000+epoch)
    for offset, sample in enumerate(loader, cursor):
        started = time.monotonic()
        result = measured_forward(model, sample["clips"], args, sides=sample.get("side"))
        record = {"StudyInstanceUID": sample["uid"]}
        for group, severity, probability in zip(model.groups, result["severity"].float().cpu().tolist(), result["binary_probability"].float().cpu().tolist()):
            record.update({f"{group}_sev": float(severity), f"{group}_bin": float(probability)})
        for name in ("calcif", "thrombus", "cto"):
            if f"lesion_{name}_probability" in result:
                record.update({f"{g}_lesion_{name}": float(x) for g, x in zip(model.groups, result[f"lesion_{name}_probability"].float().cpu().tolist())})
            if f"lesion_{name}_study_logit" in result:
                record[f"study_lesion_{name}"] = float(result[f"lesion_{name}_study_logit"].float().sigmoid().cpu())
        for name in ("stent", "timi", "failed"):
            if f"{name}_probability" in result:
                record.update({f"{g}_{name}": float(x) for g, x in zip(model.groups, result[f"{name}_probability"].float().cpu().tolist())})
        if "dominance_logit" in result:
            record["dominance_logit"] = float(result["dominance_logit"].float().cpu())
        if "visibility_probability" in result:  # v18 C
            record.update({f"{g}_visibility": float(x) for g, x in zip(model.groups, result["visibility_probability"].float().cpu().tolist())})
        if "segment_imaged" in result:  # v18 A: False = no allowed run (prediction from the not-imaged embedding)
            record.update({f"{g}_imaged": float(x) for g, x in zip(model.groups, result["segment_imaged"].float().cpu().tolist())})
        if "occluded_probability" in result:  # v19 A
            record.update({f"{g}_occluded": float(x) for g, x in zip(model.groups, result["occluded_probability"].float().cpu().tolist())})
        if "timi_flow_probability" in result:  # timi_flow_v1 stage 1: per-vessel P(TIMI 0), P(TIMI 1-2), P(TIMI 3)
            for vessel, probs in zip(TIMI_VESSELS, result["timi_flow_probability"].float().cpu().tolist()):
                record.update({f"timi_flow_{vessel}_p0": float(probs[0]), f"timi_flow_{vessel}_p12": float(probs[1]),
                               f"timi_flow_{vessel}_p3": float(probs[2])})
        if "physiology" in result:
            record.update({k:float(v.float().cpu().reshape(-1)[0]) for k,v in result["physiology"].items()})
        pending_pred.append(record)
        if str(args.device).startswith("cuda"):
            torch.cuda.synchronize(args.device)
        pending_audit.append({"StudyInstanceUID": sample["uid"], "encoder_passes": result["encoder_passes"],
                              "measured_encoder_calls": result["measured_encoder_calls"], "full_views": len(sample["clips"]),
                              "own_mask_crops": len(result["crop_specs"]), "seconds": time.monotonic()-started,
                              # v4teacher_prep (logging only, for harm gate G6): crops per segment group in this study
                              "own_mask_crop_groups": json.dumps({g: sum(s.group == gi for s in result["crop_specs"]) for gi, g in enumerate(model.groups)}),
                              "video_provenance": json.dumps(sample["video_provenance"])})
        if offset == 0:
            study_mask_image(result, sample["clips"][0], directory/"model_masks.png")
        del result
        if len(pending_pred) >= args.validation_part_size or offset+1 == len(rows):
            prediction = pd.DataFrame(pending_pred).set_index("StudyInstanceUID")
            audit = pd.DataFrame(pending_audit)
            stem = f"part_{part_start:06d}"
            pp, ap = parts_dir/f"{stem}_predictions.parquet", parts_dir/f"{stem}_audit.parquet"
            prediction.to_parquet(pp)
            audit.to_parquet(ap, index=False)
            write_json_atomic(parts_dir/f"{stem}.json", {"state": "complete", "signature": signature,
                              "start": part_start, "stop": offset+1, "predictions": pp.name, "audit": ap.name,
                              "predictions_sha256": sha256_file(pp), "audit_sha256": sha256_file(ap)})
            pred_parts.append(prediction)
            audit_parts.append(audit)
            pending_pred, pending_audit, part_start = [], [], offset+1
            print(json.dumps({"phase": "validation", "epoch": epoch, "committed_studies": offset+1, "total": len(rows)}), flush=True)
            if run:
                run.log({"validation/epoch": epoch, "validation/committed_studies": offset+1})
    del loader
    if not pred_parts:
        raise ValueError("No validation predictions were produced")
    pred, audit = pd.concat(pred_parts), pd.concat(audit_parts, ignore_index=True)
    if pred.index.astype(str).tolist() != rows.uid.astype(str).tolist():
        raise ValueError("Final validation predictions do not cover the exact frozen order")
    return pred, audit


def selected_distal_score(table):
    required = ("dist_lad", "dist_lcx", "pda", "posterolateral")
    distal = table.set_index("segment").reindex(required)
    return float(distal.r.mean()) if len(distal) == 4 and np.isfinite(distal.r).all() else float("nan")


def train(config, resume="auto"):
    args = SimpleNamespace(**config["training"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    verify_files(config["file_bindings"])
    if config["runtime_versions"] != {"torch": torch.__version__, "numpy": np.__version__, "opencv": cv2.__version__}:
        raise ValueError("Resume runtime library versions changed")
    if not (SOURCE_ROOT/"snapshot_manifest.json").is_file():
        raise ValueError("Long training must execute from an immutable launch source snapshot")
    snapshot = json.loads((SOURCE_ROOT/"snapshot_manifest.json").read_text())
    for relative, expected in snapshot["files"].items():
        if sha256_file(SOURCE_ROOT/relative) != expected:
            raise ValueError(f"Snapshot Python source was modified: {relative}")
    if sha256_file(SOURCE_ROOT/"snapshot_manifest.json") != config["source_snapshot_sha256"]:
        raise ValueError("Source snapshot manifest differs from its launch binding")
    check_authorized_configuration(config, args)
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    memory_limit(args.device, args.memory_gb)
    cohort = load_canonical_cohort(config["cohort_manifest"], config["canonical_cohort_sha256"])
    train_rows, val_rows, counts = frozen_rows(config, cohort, ALL_SEGMENTS)
    plan = get_sampling_plan(config["sampling_plan"], train_rows, ALL_SEGMENTS, epochs=args.epochs,
                             visits_per_epoch=args.steps_per_epoch, positive_share=args.positive_share, seed=args.seed,
                             positive_segments=getattr(args, "positive_segments", None), post_share=getattr(args, "post_share", 0.0),
                             postpci_share=getattr(args, "postpci_share", 0.0),
                             **({"occluded_oversample": args.occluded_oversample} if getattr(args, "occluded_oversample", 1.0) != 1.0 else {}),
                             **timi_plan_options(vars(args)))
    if plan["plan_sha256"] != config["sampling_plan_sha256"]:
        raise ValueError("Sampled study order differs from its frozen launch declaration")
    bindings = {"configuration_sha256": json_fingerprint(config), "sampling_plan_sha256": plan["plan_sha256"],
                "source_snapshot_sha256": config["source_snapshot_sha256"], "file_bindings": config["file_bindings"]}
    states = AtomicTrainingState(out, bindings)
    if resume == "required" and not states.pointer.exists():
        raise ValueError("Required committed training state is absent")
    if resume == "never" and states.pointer.exists():
        raise ValueError("Existing training state requires explicit recovery; never silently restart")
    model, lineage, physiology_config = load_model(args)
    if getattr(args, "procedure_weight", 0) and model.procedure_head is None:
        model.enable_procedure_head()  # v10: per-segment stent / final TIMI<3 / PCI-failed logits, head learning rate
    if getattr(args, "lesion_weight", 0) and model.lesion_head is None:
        model.enable_lesion_head()  # v11: per-segment calcification / thrombus / CTO logits
    if getattr(args, "lesion_pooler", False) and model.lesion_pooler is None:
        model.enable_lesion_pooler()  # v14: study-level attentive pooler over pass-1 tokens, added to the lesion logits
    if getattr(args, "dominance_weight", 0) and model.dominance_head is None:
        model.enable_dominance_head()  # v15: study coronary dominance logit (1 = left dominant)
    if getattr(args, "side_gating", False) and not model.side_gating:
        model.enable_side_gating()  # v18 A: side-gated segment attention + not-imaged embedding
    if getattr(args, "cto_collateral", False) and model.cto_collateral is None:
        model.enable_cto_collateral()  # v18 B: ungated CTO collateral path (CTO logit only)
    if getattr(args, "visibility_weight", 0) and model.visibility_head is None:
        model.enable_visibility_head()  # v18 C: per-segment visibility logit
    if getattr(args, "occluded_head", False) and model.occluded_head is None:
        model.enable_occluded_head()  # v19 A: per-segment occluded hurdle logit
    # v21 (step3/v21_prep): crop-planning switches; defaults reproduce this src's previous behaviour (patched filter, no fallback)
    model.patched_filter = bool(getattr(args, "patched_filter", True))
    model.soft_fallback_tau = getattr(args, "soft_fallback_tau", None)
    if getattr(args, "segment_pooler", False) and model.segment_pooler is None:
        # segment_token_pooler_v1: zero-gated joint token pooler; C0 = frozen (trainable False), P = trainable
        model.enable_segment_pooler(trainable=bool(getattr(args, "segment_pooler_trainable", False)))
    report_teacher = None
    if getattr(args, "report_align_teacher", None):
        # report_align_v1: frozen DeepCORO-CLIP study embedding per train row uid (training-time teacher only; bound by sha256)
        saved = np.load(args.report_align_teacher)
        report_teacher = {str(u): torch.from_numpy(e).float() for u, e in zip(saved["uids"], saved["emb"])}
        if model.report_align_head is None:
            model.enable_report_align_head(int(saved["emb"].shape[1]), seed=args.seed+4242)
    timi_lookup = None
    if getattr(args, "timi_head", False) and model.timi_head is None:
        # timi_flow_v1 stage 1: created in BOTH arms (own seed, fork_rng), so the weight-0 control differs only by the loss weight
        model.enable_timi_head(seed=args.seed+5151)
    if getattr(args, "timi_weight", 0):
        if model.timi_head is None or not getattr(args, "timi_labels", None):
            raise ValueError("timi_weight needs timi_head and timi_labels")
        timi_lookup = load_timi_lookup(args.timi_labels)  # bytes verified above (file_bindings["timi_labels"])
    model.decoder_checkpointing = bool(getattr(args, "decoder_checkpointing", False))  # memory only, same gradients
    if getattr(args, "pressure_weight", 0) and model.physiology_head is None:
        # v12: LAD FFR/iFR head (physiology_head.PhysiologyHead) on LM/LAD/D1/D2 pooled features, no geometry input
        from physiology_head import PhysiologyHead
        idx = tuple(model.groups.index(g) for g in ("left_main", "prox_lad", "mid_lad", "dist_lad", "D1", "D2"))
        physiology_config = dict(feature_dim=len(idx)*model.q.shape[1], geometry_dim=0, group_indices=idx)
        model.physiology_head = PhysiologyHead(**physiology_config).to(model.q.device)
        with torch.no_grad():  # start at the typical value (~.85) and a neutral abnormal logit, not at sigmoid(0)*1.05
            last = model.physiology_head.net[-1]; last.weight.mul_(.1); last.bias.copy_(last.bias.new_tensor([1.45, 1.45, 0., 0.]))
    if tuple(model.groups) != tuple(ALL_SEGMENTS) or not hasattr(model, "block_indices"):
        raise ValueError("This candidate requires all18 groups and actual intermediate feature taps")
    lineage = {**lineage, "canonical_cohort_sha256": cohort.attrs["sha256"],
               "ancestry_audit_complete": cohort.attrs["ancestry_audit_complete"], "defensible_cohort_verified": False,
               "source_snapshot_sha256": config["source_snapshot_sha256"], "sampling_plan_sha256": plan["plan_sha256"],
               "training_scope": "3x3000 sampled study visits with replacement; not three full population passes",
               "teacher_patient_ancestry_verified": False, "validated": False, "target_gates_claimed": False,
               "study_severity_loss": "normalized MAE+0.1 across-study per-anatomical-group CCC+0.3 threshold BCE",
               "selection": "mean raw-validation r of four distal segments; every r finite; no test selection"}
    masks = CachedMasks(args.mask_manifest, "train", augment=True)
    allowed = set(cohort.index[cohort.eligible_corrected_train].astype(str))
    masks.rows = [r for r in masks.rows if r["source"] == "arcade" or str(r.get("uid")) in allowed]
    if not masks.rows:
        raise ValueError("No canonical training or gold ARCADE mask examples remain")
    # Verify cached pixel, actual teacher-probability, uncertainty and label
    # bytes. Cached final-token arrays are not used with the updating trunk.
    for row in masks.rows:
        p = Path(row["cache"])
        if not p.is_absolute():
            p = masks.root/p
        if row.get("cache_sha256") != sha256_file(p):
            raise ValueError("Mask pixel/teacher/label cache bytes differ from their audited manifest")
    optimizer, trainable = configure_study_training(model, args, True)
    if getattr(args, "block_checkpoint_chunk", 0):  # memory only, same gradients (after the line above, which sets the per-call mode)
        enable_chunked_block_checkpointing(model.enc, int(args.block_checkpoint_chunk))
    threshold = torch.tensor([.5 if g == "left_main" else .7 for g in model.groups], device=args.device)
    class_weights = torch.ones(26, device=args.device)
    class_weights[0], class_weights[list(DISTAL_CLASSES)] = .15, 3
    mask_rng = np.random.default_rng(args.seed+1801)
    progress = {"phase": "training", "epoch": 0, "next_study": 0, "best_score": -float("inf"), "best_epoch": None,
                "history": [], "timings": [], "graph_records": [], "seen_studies": [], "optimizer_updates_total": 0,
                "last_periodic_study": 0, "epoch_graph_start": 0, "epoch_optimizer_updates": 0,
                "pending_graphs": 0, "optimizer_accumulated_studies": 0}
    if states.pointer.exists():
        progress = states.restore(states.read(), model, optimizer, device=args.device, mask_generator=mask_rng)
        print(json.dumps({"recovery": "restored model,optimizer,RNG,immutable study order", "epoch": progress["epoch"],
                          "next_study": progress["next_study"], "phase": progress["phase"]}), flush=True)
    manifest = {"state": "training", "input_protocol": "raw_diagnostic_readable_cap12_v3", "cohort_counts": counts,
                "sampling": plan["declaration"], "canonical_cohort_sha256": cohort.attrs["sha256"],
                "ancestry_audit_complete": cohort.attrs["ancestry_audit_complete"], "teacher_patient_ancestry_verified": False,
                "lineage": lineage, "test_used_for_selection": False, "target_gates_claimed": False,
                "source_snapshot_sha256": config["source_snapshot_sha256"], "bindings_sha256": states.binding_sha,
                "mask_supervision_samples": len(masks), "mask_source_counts": pd.Series([r["source"] for r in masks.rows]).value_counts().to_dict(),
                "mask_source_manifest_sha256": sha256_file(args.mask_manifest),
                "mask_loss": "CE+foregroundDice+0.1softclDice+actual teacher probability KL; class0=.15, distal classes=3; uncertainty retained",
                "runtime_sampling": "uniform16 across native frames; native FPS/indices recorded, no15FPS normalization claim"}
    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project="deepcoro-segmentation", entity="mhi_ai", id=config["wandb_run_id"], resume="allow",
                         name="integrated_multilayer_v2_3x3000_raw_canonical", config={**vars(args), **manifest},
                         dir=str(out))
        run.summary.update({"target_gates_claimed": False, "teacher_patient_ancestry_verified": False,
                            "ancestry_audit_complete": False, "training_scope": "3 sampled epochs x3000studyvisits"})
    try:
        if not states.pointer.exists():
            states.save(model, optimizer, progress, device=args.device, mask_generator=mask_rng, wandb_run_id=config["wandb_run_id"])
        if progress["phase"] != "complete":
            write_json_atomic(out/"manifest.json", manifest)
        seen = set(progress["seen_studies"])
        dataset = StudyClips(train_rows, model.groups, args.max_views, sampling=getattr(args, "frame_sampling", "uniform16"),
                             side_lookup=side_lookup_for(args, model))
        uid_to_index = {str(uid):i for i,uid in enumerate(train_rows.uid)}
        while progress["epoch"] < args.epochs:
            epoch = progress["epoch"]
            epoch_dir, checkpoint = out/f"epoch_{epoch:02d}_val", out/f"epoch_{epoch:02d}.pt"
            if progress["phase"] == "training":
                model.train()
                model.mask_decoder.eval()  # proven v1 body fixed; v2 adapters still trainable
                model.enc.train()
                sampled_uids = plan["study_uids_by_epoch"][epoch]
                indices = [uid_to_index[uid] for uid in sampled_uids[progress["next_study"]:]]
                loader = make_loader(Subset(dataset, indices), args, args.seed+epoch+800)
                accumulator = ViewBoundedStudyBatch(optimizer, trainable, threshold, max_views=args.graph_view_budget,
                                                    max_studies=args.study_batch_size, optimizer_studies=args.optimizer_studies,
                                                    severity_loss=args.severity_loss, ccc_weight=args.ccc_weight, binary_weight=args.binary_weight)
                local_records, local_updates = 0, 0
                if getattr(args, "warmup_steps", 0):  # v22: all groups warm up linearly over the first warmup_steps optimizer updates
                    accumulator.update_offset = progress["optimizer_updates_total"]
                    accumulator.lr_schedule = lambda u, w=int(args.warmup_steps): min(1.0, (u + 1) / w)
                    if getattr(args, "cosine_floor", None) is not None:  # v23: warm-up, then cosine decay to cosine_floor x peak at the last update
                        import math
                        total = max(1, (args.epochs*args.steps_per_epoch)//args.optimizer_studies)
                        def _sched(u, w=int(args.warmup_steps), T=total, f=float(args.cosine_floor)):
                            if u < w: return (u + 1) / w
                            t = min(1.0, (u - w) / max(1, T - w)); return f + (1 - f) * 0.5 * (1 + math.cos(math.pi * t))
                        accumulator.lr_schedule = _sched

                def sync_accumulator():
                    nonlocal local_records, local_updates
                    progress["graph_records"].extend({"epoch": epoch, **r} for r in accumulator.records[local_records:])
                    local_records = len(accumulator.records)
                    updates = accumulator.optimizer_updates-local_updates
                    progress["optimizer_updates_total"] += updates
                    progress["epoch_optimizer_updates"] += updates
                    local_updates = accumulator.optimizer_updates
                    progress["pending_graphs"] = len(accumulator.pending)
                    progress["optimizer_accumulated_studies"] = accumulator.accumulated

                def periodic_commit():
                    sync_accumulator()
                    if (not accumulator.pending and not accumulator.accumulated
                            and progress["next_study"]-progress["last_periodic_study"] >= args.checkpoint_every):
                        progress["last_periodic_study"] = progress["next_study"]
                        progress["seen_studies"] = sorted(seen)
                        pointer = states.save(model, optimizer, progress, device=args.device, mask_generator=mask_rng,
                                              wandb_run_id=config["wandb_run_id"])
                        print(json.dumps({"checkpoint": pointer}), flush=True)

                start_offset = progress["next_study"]
                for step, sample in enumerate(loader, start_offset):
                    started = time.monotonic()
                    if sample["uid"] != sampled_uids[step]:
                        raise ValueError("Loader order differs from frozen sampled training order")
                    views = len(sample["clips"])
                    accumulator.before_study(views)
                    periodic_commit()  # flushed old graphs before allocating the next one
                    result = measured_forward(model, sample["clips"], args, sides=sample.get("side"))
                    target = sample["severity"].to(args.device)
                    auxiliary = result["severity"].new_zeros((), dtype=torch.float32)
                    if getattr(args, "procedure_weight", 0) and "stent_logits" in result:
                        procedure_target = sample["procedure"].to(args.device)
                        for k, name in enumerate(("stent", "timi", "failed")):
                            known = torch.isfinite(procedure_target[k])
                            if known.any():
                                auxiliary = auxiliary+args.procedure_weight*torch.nn.functional.binary_cross_entropy_with_logits(
                                    result[f"{name}_logits"].float()[known], procedure_target[k][known])
                    if getattr(args, "lesion_weight", 0) and "lesion_calcif_logits" in result:
                        lesion_target = sample["lesion"].to(args.device)
                        for k, name in enumerate(("calcif", "thrombus", "cto")):
                            known = torch.isfinite(lesion_target[k])
                            if known.any():
                                auxiliary = auxiliary+args.lesion_weight*torch.nn.functional.binary_cross_entropy_with_logits(
                                    result[f"lesion_{name}_logits"].float()[known], lesion_target[k][known])
                                if getattr(args, "lesion_study_weight", 0) and f"lesion_{name}_study_logit" in result:
                                    # v14: "any segment positive" target for the study-level logit
                                    auxiliary = auxiliary+args.lesion_study_weight*torch.nn.functional.binary_cross_entropy_with_logits(
                                        result[f"lesion_{name}_study_logit"].float(), lesion_target[k][known].max())
                    if getattr(args, "pressure_weight", 0) and "physiology" in result:
                        from physiology_head import physiology_loss
                        pressure_target = sample["pressure"].to(args.device)
                        for k in (0, 1):  # 0 FFR, 1 iFR; each observed modality supervises its own output
                            if torch.isfinite(pressure_target[k]):
                                auxiliary = auxiliary+args.pressure_weight*physiology_loss(
                                    result["physiology"], pressure_target[k].reshape(1), torch.tensor([k == 0], device=args.device))
                    if getattr(args, "anchor_weight", 0):
                        # v15: keep pre-PCI severity near cached v13 epoch 0 (rows without a cached value: no term)
                        anchor = sample["anchor"].to(args.device)
                        known = torch.isfinite(anchor)
                        if getattr(args, "severity_loss_below_99_only", False):  # v19 B: no anchor on labels >= 99%
                            known = known & ~(sample["severity"].to(args.device) >= OCCLUDED_LABEL)
                        if known.any():
                            auxiliary = auxiliary+args.anchor_weight*((result["severity"].float()[known]-anchor[known])/100).square().mean()
                    if getattr(args, "pressure_distill_weight", 0) and "physiology" in result:
                        # v16: match the averaged teacher's pressure outputs (soft BCE on both logits + value, as physiology_loss)
                        pt = sample["pressure_teacher"].to(args.device)
                        if torch.isfinite(pt).all():
                            ph = result["physiology"]; soft = torch.nn.functional.binary_cross_entropy_with_logits
                            auxiliary = auxiliary+args.pressure_distill_weight*(
                                soft(ph["ffr_logit"].float().reshape(-1), pt[2:3].sigmoid())+soft(ph["ifr_logit"].float().reshape(-1), pt[3:4].sigmoid())
                                +4.0*(torch.nn.functional.smooth_l1_loss(ph["ffr"].float().reshape(-1), pt[0:1], beta=0.05)
                                      +torch.nn.functional.smooth_l1_loss(ph["ifr"].float().reshape(-1), pt[1:2], beta=0.05)))
                    if getattr(args, "lesion_distill_weight", 0) and "lesion_calcif_logits" in result:
                        # v16: keep the teacher's (v15) lesion outputs: soft BCE on segment logits and study logits
                        lt, ls = sample["lesion_teacher"].to(args.device), sample["lesion_study_teacher"].to(args.device)
                        soft = torch.nn.functional.binary_cross_entropy_with_logits
                        for k, name in enumerate(("calcif", "thrombus", "cto")):
                            known = torch.isfinite(lt[k])
                            if known.any():
                                auxiliary = auxiliary+args.lesion_distill_weight*soft(result[f"lesion_{name}_logits"].float()[known], lt[k][known].sigmoid())
                            if torch.isfinite(ls[k]) and f"lesion_{name}_study_logit" in result:
                                auxiliary = auxiliary+args.lesion_distill_weight*soft(result[f"lesion_{name}_study_logit"].float().reshape(-1), ls[k:k+1].sigmoid())
                    if getattr(args, "postpci_distill_weight", 0):
                        # v20: '::post' rows, keep severity near the teacher mean (same form as the anchor; v19 B: labels < 99% only)
                        post_anchor = sample["post_anchor"].to(args.device)
                        known = torch.isfinite(post_anchor)
                        if getattr(args, "severity_loss_below_99_only", False):
                            known = known & ~(sample["severity"].to(args.device) >= OCCLUDED_LABEL)
                        if known.any():
                            auxiliary = auxiliary+args.postpci_distill_weight*((result["severity"].float()[known]-post_anchor[known])/100).square().mean()
                    if getattr(args, "procedure_distill_weight", 0) and "stent_logits" in result:
                        # v20: '::post' rows, soft BCE of the stent / TIMI<3 / failed logits to the teacher-mean probability
                        pdt = sample["procedure_teacher"].to(args.device); soft = torch.nn.functional.binary_cross_entropy_with_logits
                        for k, name in enumerate(("stent", "timi", "failed")):
                            known = torch.isfinite(pdt[k])
                            if known.any():
                                auxiliary = auxiliary+args.procedure_distill_weight*soft(result[f"{name}_logits"].float()[known], pdt[k][known].sigmoid())
                    if getattr(args, "dominance_weight", 0) and "dominance_logit" in result:
                        dom = sample["dominance"].to(args.device)
                        if torch.isfinite(dom).all() and float(dom[1]) > 0:
                            auxiliary = auxiliary+args.dominance_weight*dom[1]*torch.nn.functional.binary_cross_entropy_with_logits(
                                result["dominance_logit"].float(), dom[0])
                    # v18 C visibility BCE / D negative mask BCE (None and no computation when both weights are 0)
                    v18_term, v18_parts = v18_auxiliary(result, sample, model.groups, visibility_weight=getattr(args, "visibility_weight", 0.),
                                                        negative_mask_weight=getattr(args, "negative_mask_weight", 0.),
                                                        negative_mask_frame_stride=getattr(args, "negative_mask_frame_stride", 1))
                    if v18_term is not None:
                        auxiliary = auxiliary+v18_term
                        del v18_term
                    # v19 A occluded focal BCE / C P(CTO) <= P(occluded) hinge (None and no computation when both weights are 0)
                    v19_term, v19_parts = v19_auxiliary(result, sample, model.groups, occluded_weight=getattr(args, "occluded_weight", 0.),
                                                        occluded_focal_gamma=getattr(args, "occluded_focal_gamma", 2.),
                                                        cto_le_occluded_weight=getattr(args, "cto_le_occluded_weight", 0.))
                    if v19_term is not None:
                        auxiliary = auxiliary+v19_term
                        del v19_term
                    timi_parts = {}
                    if timi_lookup is not None:  # timi_flow_v1 stage 1: ordinal NLL on labelled vessels (weight 0: never reached)
                        timi_term, timi_parts = timi_auxiliary(result, timi_lookup.get(str(sample["uid"])), timi_weight=args.timi_weight)
                        if timi_term is not None:
                            auxiliary = auxiliary+timi_term
                            del timi_term
                    report_parts = {}
                    accumulator.last_report_align = None
                    if report_teacher is not None and "report_align_embedding" in result:
                        teacher = report_teacher.get(str(sample["uid"]))
                        if teacher is not None:  # report_align_v1: cosine distillation to the frozen CLIP study embedding
                            align = 1-torch.nn.functional.cosine_similarity(result["report_align_embedding"].float(),
                                                                            teacher.to(args.device), dim=0)
                            auxiliary = auxiliary+args.report_align_weight*align
                            accumulator.last_report_align = align
                            report_parts = {"report_align_loss": float(align.detach())}
                    if step % args.mask_every == 0:
                        mask_loss, _ = mask_retention_loss(model, masks[int(mask_rng.integers(len(masks)))], args.device, class_weights, amp)
                        auxiliary = auxiliary+args.mask_weight*mask_loss
                        del mask_loss
                    label_extra = {}
                    if getattr(args, "stenosis_label_weight", False):  # v17 arm A: repaired labels carry weight .5
                        label_extra["weight"] = sample["severity_weight"].to(args.device)
                    if getattr(args, "postpci_onesided", False):  # v17 arm C: '0 by convention' -> target <= 30%
                        label_extra["onesided"] = sample["onesided"].to(args.device)
                    if getattr(args, "severity_loss_below_99_only", False):  # v19 B: % regression only on labels < 99%
                        label_extra["regression_mask"] = ~(target >= OCCLUDED_LABEL)
                    accumulator.add(result["severity"].float()/100, result["binary_logits"].float(), target,
                                    auxiliary, views, uid=sample["uid"], **label_extra)
                    if step == 0:
                        study_mask_image(result, sample["clips"][0], out/f"epoch_{epoch:02d}_train_masks.png")
                    if str(args.device).startswith("cuda"):
                        torch.cuda.synchronize(args.device)
                    progress["timings"].append({"epoch": epoch, "step": step, "uid": sample["uid"], "full_views": views,
                                                "crops": len(result["crop_specs"]), "measured_encoder_calls": result["measured_encoder_calls"],
                                                "seconds": time.monotonic()-started,
                                                "peak_allocated_gib": torch.cuda.max_memory_allocated(args.device)/1024**3, **v18_parts, **v19_parts, **report_parts, **timi_parts})
                    seen.add(sample["uid"])
                    progress["next_study"] = step+1
                    del result, auxiliary, target
                    if step+1 == args.steps_per_epoch:
                        accumulator.finish()
                    periodic_commit()
                    if (step+1) % 25 == 0:
                        recent = progress["graph_records"][-25:]
                        update = {"train/epoch": epoch, "train/study_position": step+1,
                                  "train/loss_recent": float(np.mean([r["loss"] for r in recent])),
                                  "train/unique_studies_seen": len(seen), "train/optimizer_updates": progress["optimizer_updates_total"], "train/lr_head": optimizer.param_groups[-1]["lr"], "train/lr_encoder_top": optimizer.param_groups[0]["lr"],
                                  "train/peak_allocated_gib": progress["timings"][-1]["peak_allocated_gib"]}
                        if timi_lookup is not None:  # timi_flow_v1 stage 1 (absent otherwise: the log line is unchanged)
                            tl = [t["timi_loss"] for t in progress["timings"][-25:] if "timi_loss" in t]
                            update["train/timi_loss_recent"] = float(np.mean(tl)) if tl else float("nan")
                            update["train/timi_studies_recent"] = len(tl)
                        print(json.dumps(update), flush=True)
                        if run:
                            run.log(update)
                accumulator.finish()
                sync_accumulator()
                del loader, accumulator
                if progress["next_study"] != args.steps_per_epoch:
                    raise ValueError("An epoch did not complete its exact authorized sampled study budget")
                progress["seen_studies"] = sorted(seen)
                pd.DataFrame(progress["timings"]).to_csv(out/"training_timings.csv", index=False)
                pd.DataFrame(progress["graph_records"]).to_csv(out/"graph_batches.csv", index=False)
                save_model(model, checkpoint, lineage, physiology_config, args, epoch=epoch,
                           bindings_sha256=states.binding_sha, completed_sampled_study_visits=args.steps_per_epoch)
                progress.update(phase="validation", epoch_checkpoint_sha256=sha256_file(checkpoint),
                                pending_graphs=0, optimizer_accumulated_studies=0)
                states.save(model, optimizer, progress, device=args.device, mask_generator=mask_rng, wandb_run_id=config["wandb_run_id"])
            if progress["phase"] == "validation":
                if sha256_file(checkpoint) != progress["epoch_checkpoint_sha256"]:
                    raise ValueError("Saved epoch checkpoint changed before validation recovery")
                pv, audit = resumable_validation(model, val_rows, args, epoch_dir, progress["epoch_checkpoint_sha256"],
                                                  states.binding_sha, run=run, epoch=epoch)
                table = metrics(pv, val_rows, model.groups)
                score = selected_distal_score(table)
                pv.to_parquet(epoch_dir/"val_predictions.parquet")
                audit.to_csv(epoch_dir/"val_pass_audit.csv", index=False)
                table.to_csv(epoch_dir/"val_metrics.csv", index=False)
                write_complete_manifest(epoch_dir/"manifest.json", epoch_dir/"val_predictions.parquet", audit,
                                         checkpoint, manifest["input_protocol"], lineage=lineage, split="val", base={"epoch": epoch})
                records = progress["graph_records"][progress["epoch_graph_start"]:]
                log = {"epoch": epoch, "train/loss": float(np.mean([r["loss"] for r in records])),
                       "val/distal_mean_r": score, "val/all18_mean_r": float(table.r.mean()), "val/all18_macro_auroc": float(table.auroc.mean()),
                       "train/graph_batches": len(records), "train/singleton_graph_batches": sum(r["studies"] == 1 for r in records),
                       "train/max_graph_views": max(r["full_views"] for r in records), "train/optimizer_updates": progress["epoch_optimizer_updates"],
                       "train/study_visits": args.steps_per_epoch, "train/unique_studies_seen_total": len(seen),
                       **{f"train/{key}": float(np.mean([r[key] for r in records])) for key in ("mae", "ccc_loss", "ccc_valid_segments", "bce", "auxiliary")},
                       **{f"val/r_{r.segment}": r.r for r in table.itertuples()}}
                progress["history"].append(log)
                pd.DataFrame(progress["history"]).to_csv(out/"history.csv", index=False)
                if np.isfinite(score) and score > progress["best_score"]:
                    progress.update(best_score=score, best_epoch=epoch)
                    shutil.copyfile(checkpoint, out/"best.pt.tmp")
                    (out/"best.pt.tmp").replace(out/"best.pt")
                    for name in ("val_predictions.parquet", "val_pass_audit.csv", "val_metrics.csv"):
                        shutil.copyfile(epoch_dir/name, out/name)
                    if (epoch_dir/"model_masks.png").exists():
                        shutil.copyfile(epoch_dir/"model_masks.png", out/"selected_val_masks.png")
                if run:
                    import wandb
                    run.log(log | {"train/masks": wandb.Image(str(out/f"epoch_{epoch:02d}_train_masks.png")),
                                   "val/masks": wandb.Image(str(epoch_dir/"model_masks.png"))})
                print(json.dumps(log), flush=True)
                progress.update(epoch=epoch+1, next_study=0, phase="training" if epoch+1 < args.epochs else "complete",
                                last_periodic_study=0, epoch_graph_start=len(progress["graph_records"]), epoch_optimizer_updates=0,
                                pending_graphs=0, optimizer_accumulated_studies=0)
                states.save(model, optimizer, progress, device=args.device, mask_generator=mask_rng, wandb_run_id=config["wandb_run_id"])
        if progress["best_epoch"] is None:
            raise RuntimeError("No finite all-four-distal validation checkpoint can be selected")
        write_complete_manifest(out/"manifest.json", out/"val_predictions.parquet", pd.read_csv(out/"val_pass_audit.csv"),
                                 out/"best.pt", manifest["input_protocol"], lineage=lineage, split="val",
                                 base={**manifest, "selected_epoch": progress["best_epoch"], "selected_distal_mean_r": progress["best_score"],
                                       "completed_epochs": args.epochs, "completed_sampled_study_visits": args.epochs*args.steps_per_epoch})
        if run:
            run.summary.update({"selected_epoch": progress["best_epoch"], "selected_distal_mean_r": progress["best_score"], "target_gates_claimed": False})
            run.finish()
    except BaseException as exc:
        write_json_atomic(out/"failure.json", {"state": "failed", "error": repr(exc), "traceback": traceback.format_exc(),
                                               "committed_resume_pointer": json.loads(states.pointer.read_text()) if states.pointer.exists() else None})
        if run:
            run.finish(exit_code=1)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", choices=("auto", "required", "never"), default="auto")
    args = parser.parse_args()
    train(json.loads(Path(args.config).read_text()), args.resume)


if __name__ == "__main__":
    main()
