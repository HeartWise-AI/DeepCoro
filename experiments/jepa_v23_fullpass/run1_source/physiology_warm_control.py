"""Bind the completed warm physiology selection to label-free, fixed raw inputs.

This is a predeclared warm-model control. It neither chooses the main v2 body
nor treats its held-out results as permission to choose a different candidate.
The only shared frontend components are frozen low-level input/output helpers.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
COHORT_SHA = "dae79cfa55bccc143f2cd136fec894ba02ad6793c3f15a46cf43d4823b16e648"
BASELINE_SHA = "237fe6b6bf598ff18ed046e203beb476af08a46e32caa78ca0309ef538e35277"
SUPPLEMENT_SHA = "ac233c83f43b27ce699fb58d836468bf5377c013481b174647acd12c57e41c8e"
RAW_PROTOCOL_SHA = "0f7d4037f7d58bffb7ac3bdfe9ba4cf168a2f6a35dcce20d2767219717f9572f"
SHARED_HELPER = HERE / "physiology_frozen_outputs.py"
if not SHARED_HELPER.exists():
    SHARED_HELPER = HERE / "integrated_final_eval_protocol_v3/source/infer_integrated_frozen_bags.py"
spec = importlib.util.spec_from_file_location("physiology_frozen_outputs", SHARED_HELPER)
shared = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = shared
spec.loader.exec_module(shared)
sha, digest, write = shared.sha, shared.digest, shared.atomic_json
_RUNTIME = None
_RUNTIME_SOURCE = None


def verified_selection(folder, training):
    """Audit the already completed rule without selecting from held-out outcomes."""
    folder, training = Path(folder).resolve(), Path(training).resolve()
    watcher = json.loads((folder / "watcher_state.json").read_text())
    complete = json.loads((training / "training_complete.json").read_text())
    if watcher["status"] != "complete" or complete["completed_epochs"] != 3:
        raise ValueError("All three warm epochs and the raw-validation watcher must be terminal")
    selection = json.loads((folder / "raw_selection_manifest.json").read_text())
    if (selection["input_protocol_sha256"] != RAW_PROTOCOL_SHA or selection["test_used_for_selection"]
            or selection["test_inference_performed"] or selection["ensemble"]):
        raise ValueError("Warm selection is not the frozen validation-only single-model protocol")
    rows = selection["all_epochs"]
    if sorted(r["epoch"] for r in rows) != [0, 1, 2]:
        raise ValueError("Every predeclared epoch must have a raw-validation result")
    expected = sorted(rows, key=lambda r: (-r["raw_validation_auroc"], r["epoch"]))[0]
    if selection["selected"] != expected:
        raise ValueError("Completed choice differs from pooled raw-validation AUROC/earliest tie rule")
    evidence = []
    for row in sorted(rows, key=lambda r: r["epoch"]):
        epoch = folder / f"epoch_{row['epoch']:02d}"
        manifest = json.loads((epoch / "raw_val_manifest.json").read_text())
        metric = pd.read_csv(epoch / "raw_val_metrics.csv").set_index("subset").loc["all"]
        if (manifest["state"] != "complete" or manifest["checkpoint_sha256"] != row["checkpoint_sha256"]
                or manifest["runtime"]["n_studies"] != 283 or int(metric.n_rows) != 302
                or int(metric.n_patients) != 266 or float(metric.auroc) != row["raw_validation_auroc"]
                or sha(row["checkpoint"]) != row["checkpoint_sha256"]
                or sha(manifest["runtime"]["prediction_path"]) != manifest["runtime"]["predictions_sha256"]):
            raise ValueError("Raw validation evidence/checkpoint bytes changed")
        evidence.append(dict(epoch=row["epoch"], manifest_sha256=sha(epoch / "raw_val_manifest.json"),
                             metrics_sha256=sha(epoch / "raw_val_metrics.csv")))
    checkpoint = Path(selection["selected_checkpoint"]).resolve()
    if sha(checkpoint) != expected["checkpoint_sha256"]:
        raise ValueError("Copied selected warm checkpoint differs from the chosen saved epoch")
    return dict(state="validation_selection_locked", selected={**expected, "checkpoint": str(checkpoint)},
                criterion=selection["selection_criterion"], raw_selection_sha256=sha(folder / "raw_selection_manifest.json"),
                raw_validation_evidence=evidence, raw_validation_folder=str(folder),
                training_manifest_sha256=sha(training / "manifest.json"),
                training_completion_sha256=sha(training / "training_complete.json"),
                test_used_for_selection=False, test_inference_preceded_lock=False,
                target_gates_claimed=False)


def verify_union(baseline_path, supplement_path, union_path):
    _, baseline = shared.read_bags(baseline_path, BASELINE_SHA, 3321)
    if sha(supplement_path) != SUPPLEMENT_SHA:
        raise ValueError("The single independently probed supplement changed")
    supplement = json.loads(Path(supplement_path).read_text())
    if (supplement["extends_shared_manifest_sha256"] != BASELINE_SHA or supplement["n_all_empty_studies"]
            or supplement["test_model_inference_performed"] or len(supplement["studies"]) != 1):
        raise ValueError("Supplement is not the frozen outcome-free single-study readability audit")
    payload, union = shared.read_bags(union_path, expected_studies=3322)
    mapping = {str(c["StudyInstanceUID"]): c["FileNames"] for c in baseline}
    for row in supplement["studies"]:
        uid = str(row["StudyInstanceUID"])
        if uid in mapping:
            raise ValueError("Supplement unexpectedly overlaps the frozen baseline study IDs")
        mapping[uid] = row["FileNames"]
    if mapping != {str(c["StudyInstanceUID"]): c["FileNames"] for c in union} or payload["canonical_cohort_sha256"] != COHORT_SHA:
        raise ValueError("Full union differs from the unchanged baseline bags plus frozen supplement")
    return payload, union


def validation_bag_source_review(folder, raw):
    """Bind actual ordered validation bags and execution sources for every epoch."""
    folder, raw = Path(folder), Path(raw)
    frozen = json.loads((raw / "manifest.json").read_text())
    rows = pd.read_parquet(raw / "val_studies.parquet", columns=["uid", "files"])
    if sha(raw / "val_studies.parquet") != frozen["cohorts"]["val"]["study_rows_sha256"]:
        raise ValueError("Fixed raw-validation study metadata bytes changed")
    expected = [dict(StudyInstanceUID=str(r.uid), FileNames=list(r.files)) for r in rows.itertuples()]
    if len(expected) != 283 or len({c["StudyInstanceUID"] for c in expected}) != 283:
        raise ValueError("Fixed pressure validation must retain all283unique study bags")
    _, shared_val = shared.read_bags(frozen["shared_val_bags"], frozen["shared_val_bags_sha256"])
    shared_mapping = {str(c["StudyInstanceUID"]):c["FileNames"] for c in shared_val}
    if any(shared_mapping.get(c["StudyInstanceUID"]) != c["FileNames"] for c in expected):
        raise ValueError("Pressure-validation inputs differ from the shared literal raw bags")
    records = []
    for epoch in range(3):
        root = folder / f"epoch_{epoch:02d}"
        actual = json.loads((root / "raw_val_manifest.json").read_text())
        marker = json.loads((root / "frozen_evaluation.json").read_text())
        actual_bags = [{k:c[k] for k in ("StudyInstanceUID", "FileNames")} for c in actual["studies"]]
        if (actual_bags != expected or actual["input_protocol"] != frozen
                or marker["input_protocol_sha256"] != RAW_PROTOCOL_SHA or marker["test_inference"]
                or marker["validation_rows_sha256"] != frozen["cohorts"]["val"]["study_rows_sha256"]
                or marker["execution_sources_sha256"] != frozen["execution_source_hashes_sha256"]):
            raise ValueError("Epoch validation actual bags or executed-source binding differ")
        if any(c["encoder_passes"] > 2 or [v["FileName"] for v in c["video_provenance"]] != c["FileNames"] for c in actual["studies"]):
            raise ValueError("Actual validation pixel provenance or measured encoder-call budget differs")
        records.append(dict(epoch=epoch, actual_bags_sha256=digest(actual_bags),
                            source_sha256=marker["execution_sources_sha256"], marker_sha256=sha(root / "frozen_evaluation.json")))
    return dict(state="complete", fixed_unique_validation_studies=283, actual_ordered_bags_sha256=digest(expected),
                exact_shared_val_bags_sha256=frozen["shared_val_bags_sha256"], epochs=records,
                actual_warm_sources_sha256=frozen["execution_source_hashes_sha256"],
                identical_inputs_and_sources_all3epochs=True, clinical_test_outcomes_read=False)


def prepare(a):
    out = Path(a.out).resolve()
    if out.exists():
        raise FileExistsError("A warm control protocol is immutable; choose a new version")
    lock = verified_selection(a.validation, a.training)
    raw = Path(a.raw_protocol).resolve()
    if sha(raw / "manifest.json") != RAW_PROTOCOL_SHA:
        raise ValueError("Frozen raw-validation input/source protocol changed")
    raw_manifest = json.loads((raw / "manifest.json").read_text())
    review = validation_bag_source_review(a.validation, raw)
    union_payload, cases = verify_union(raw_manifest["shared_test_bags"], raw_manifest["test_supplement"], raw / "combined_test_bags.json")
    source_hashes = json.loads((raw / "execution_source_hashes.json").read_text())
    if sha(raw / "execution_source_hashes.json") != raw_manifest["execution_source_hashes_sha256"]:
        raise ValueError("Actual warm-validation source declaration changed")
    old_source = Path(raw_manifest["execution_snapshot"])
    for rel, value in source_hashes.items():
        if sha(old_source / rel) != value:
            raise ValueError("Actual warm-validation runtime bytes changed")
    launch = json.loads((Path(a.training) / "source_snapshot_hashes.json").read_text())
    for name, value in launch.items():
        if source_hashes.get("step3/" + name) != value:
            raise ValueError(f"Warm core source differs from its training launch: {name}")
    out.mkdir()
    source = out / "source"
    shutil.copytree(old_source, source)
    shutil.copy2(Path(__file__), source / "step3/physiology_warm_control.py")
    shutil.copy2(SHARED_HELPER, source / "step3/physiology_frozen_outputs.py")
    frozen = {str(p.relative_to(source)): sha(p) for p in sorted(source.rglob("*.py"))}
    write(source / "source_manifest.json", frozen)
    write(out / "test_bags.json", union_payload)
    write(out / "validation_bag_source_review.json", review)
    train_path = Path(a.training_bags).resolve()
    # The source intentionally retains 60 explicit all-empty TRAIN studies.
    # A view-count engineering sample is chosen from its nonempty literal bags;
    # this does not change any evaluation cohort or the source inventory.
    train_payload = json.loads(train_path.read_text())
    train_cases = train_payload["studies"]
    if train_payload.get("state") != "frozen":
        raise ValueError("TRAIN source input inventory is not frozen")
    if train_payload.get("split") != "train" or train_payload.get("canonical_cohort_sha256") != COHORT_SHA:
        raise ValueError("Parity smoke must use exact canonical original-train raw bags")
    chosen = []
    for count in (1, 3, 6, 12):
        q = sorted((c for c in train_cases if len(c["FileNames"]) == count), key=lambda c: str(c["StudyInstanceUID"]))
        if not q:
            raise ValueError("A representative fixed train bag shape is absent")
        chosen.append(q[0])
    write(out / "train_smoke_bags.json", dict(state="frozen", split="train", manifest_kind="training_engineering_inputs",
          source_bags=str(train_path), source_bags_sha256=sha(train_path),
          source_all_empty_studies=sum(not c["FileNames"] for c in train_cases), studies=chosen))
    import cv2
    protocol = dict(schema="deepcoro.warm_integrated_control.v1", state="prepared_selection_locked_no_test",
                    experiment_role="predeclared_warm_model_control", combined_goal_certified=False,
                    canonical_cohort_sha256=COHORT_SHA, producer_run=str(Path(a.training).resolve()),
                    actual_warm_launch_core_hashes=launch, producer_raw_validation_source_sha256=sha(raw / "execution_source_hashes.json"),
                    validation_bag_source_review_sha256=sha(out / "validation_bag_source_review.json"),
                    source=str(source), source_sha256=sha(source / "source_manifest.json"),
                    entrypoint_sha256=sha(source / "step3/physiology_warm_control.py"),
                    runtime_versions=dict(torch=torch.__version__, numpy=np.__version__, opencv=cv2.__version__),
                    raw_bags=str(out / "test_bags.json"), raw_bags_sha256=sha(out / "test_bags.json"),
                    train_smoke_bags=str(out / "train_smoke_bags.json"), train_smoke_bags_sha256=sha(out / "train_smoke_bags.json"),
                    original_baseline_sha256=BASELINE_SHA, original_baseline_studies=3321,
                    supplement_manifest_sha256=SUPPLEMENT_SHA, fixed_studies=len(cases),
                    fixed_pressure_test_studies=257, pressure_test_studies_in_baseline_primary=256,
                    input_protocol=union_payload["input_protocol"], input_policy="all source-diagnostic videos, confirmed shared readability exclusions, filename-sort cap12",
                    view_or_contrast_or_stent_classifier_gate=False, outcome_based_input_filter=False,
                    forward=dict(full_res=224, crop_res=224, max_views=12, crops_per_group=1),
                    required_outputs=[f"{g}_{s}" for g in shared.GROUPS for s in ("sev", "bin")] + ["ffr", "ifr", "ffr_logit", "ifr_logit"],
                    pressure_inference_modality_required=False, external_model_calls=0, actual_encoder_call_limit=2,
                    runtime_budget=dict(prediction_wall_limit_seconds=10800, smoke_wall_limit_seconds=300,
                                        device="cuda:2", memory_gb=8, max_explicit_recovery_attempts=1),
                    selection_rule_changed=False, pressure_timing_verified=False, wire_position_verified=False,
                    ancestry_audit_complete=False, unresolved_ssl_videos=24, no_final_candidate_selection_from_test=True,
                    test_inference_performed=False, target_gates_claimed=False)
    protocol["protocol_sha256"] = digest(protocol)
    lock.update(protocol_sha256=protocol["protocol_sha256"], locked_utc=datetime.now(timezone.utc).isoformat())
    lock["selection_lock_sha256"] = digest(lock)
    write(out / "protocol.json", protocol)
    write(out / "selection_lock.json", lock)
    print(json.dumps(dict(protocol_sha256=protocol["protocol_sha256"], source_sha256=protocol["source_sha256"], selection=lock["selected"]), indent=2))


def read_protocol(path):
    protocol = json.loads(Path(path).read_text())
    if digest({k: v for k, v in protocol.items() if k != "protocol_sha256"}) != protocol["protocol_sha256"]:
        raise ValueError("Frozen warm protocol changed")
    source = Path(protocol["source"])
    if sha(source / "source_manifest.json") != protocol["source_sha256"]:
        raise ValueError("Frozen source manifest changed")
    for rel, expected in json.loads((source / "source_manifest.json").read_text()).items():
        if sha(source / rel) != expected:
            raise ValueError(f"Frozen warm inference source changed: {rel}")
    if sha(__file__) != protocol["entrypoint_sha256"]:
        raise ValueError("Execute the exact frozen warm-control entrypoint")
    return protocol


def activate_runtime(protocol):
    global _RUNTIME, _RUNTIME_SOURCE
    if _RUNTIME is not None:
        if _RUNTIME_SOURCE != protocol["source_sha256"]:
            raise ValueError("A different runtime was already loaded")
        return _RUNTIME
    import cv2
    if protocol["runtime_versions"] != dict(torch=torch.__version__, numpy=np.__version__, opencv=cv2.__version__):
        raise ValueError("Frozen warm runtime package versions changed")
    source = Path(protocol["source"])
    for name in ("integrated_study", "integrated_data", "integrated_model", "physiology_head", "physiology_mask_geometry"):
        if name in sys.modules and Path(sys.modules[name].__file__).resolve().parent != source / "step3":
            raise RuntimeError("Warm inference requires a fresh process with its actual frozen runtime")
    sys.path[:0] = [str(source / "step3"), str(source / "echojepa")]
    _RUNTIME = importlib.import_module("integrated_study")
    _RUNTIME_SOURCE = protocol["source_sha256"]
    return _RUNTIME


class RawWarmBags(Dataset):
    def __init__(self, cases, protocol):
        self.cases, self.protocol = cases, protocol

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, i):
        activate_runtime(self.protocol)
        from integrated_data import load_video_clip
        case = self.cases[i]
        loaded = [load_video_clip(f, return_metadata=True) for f in case["FileNames"]]
        return dict(uid=str(case["StudyInstanceUID"]), clips=[v[0] for v in loaded], video_provenance=[v[1] for v in loaded])


def output_values(model, result):
    values = {}
    for group, severity, binary in zip(model.groups, result["severity"].float().cpu().tolist(), result["binary_probability"].float().cpu().tolist(), strict=True):
        values.update({f"{group}_sev": float(severity), f"{group}_bin": float(binary)})
    values.update({k: float(v.detach().float().cpu().reshape(-1)[0]) for k, v in result["physiology"].items()})
    return values


def require_pressure(frame, protocol):
    if set(frame.columns) != set(protocol["required_outputs"]) or not np.isfinite(frame.to_numpy(float)).all():
        raise ValueError("Every fixed study must have all36 stenosis and four pressure outputs")


def infer(a, protocol, *, smoke):
    out = Path(a.out).resolve()
    with shared.output_lease(out):
        if (out / "manifest.json").exists() and json.loads((out / "manifest.json").read_text()).get("state") == "complete":
            raise FileExistsError("Complete control outputs are immutable")
        lock = json.loads(Path(a.selection_lock).read_text())
        if (lock["state"] != "validation_selection_locked" or lock["protocol_sha256"] != protocol["protocol_sha256"]
                or digest({k: v for k, v in lock.items() if k != "selection_lock_sha256"}) != lock["selection_lock_sha256"]):
            raise ValueError("A matching completed raw-validation checkpoint lock is required")
        checkpoint, checkpoint_sha = lock["selected"]["checkpoint"], lock["selected"]["checkpoint_sha256"]
        if sha(checkpoint) != checkpoint_sha:
            raise ValueError("Selected warm checkpoint bytes changed")
        split = "train" if smoke else "test"
        path, input_sha = ((protocol["train_smoke_bags"], protocol["train_smoke_bags_sha256"]) if smoke else
                           (protocol["raw_bags"], protocol["raw_bags_sha256"]))
        _, cases = shared.read_bags(path, input_sha, 4 if smoke else 3322)
        if not smoke:
            parity = json.loads(Path(a.smoke_manifest).read_text())
            if (parity["state"] != "complete" or not parity["reference_loader_bitwise_parity"]
                    or parity["protocol_sha256"] != protocol["protocol_sha256"] or parity["checkpoint_sha256"] != checkpoint_sha):
                raise ValueError("A matching successful TRAIN-only two-loader parity smoke must precede held-out inference")
        signature = digest(dict(protocol=protocol["protocol_sha256"], selection=lock["selection_lock_sha256"], split=split,
                                input_sha256=input_sha, checkpoint_sha256=checkpoint_sha))
        access = dict(state="before_pixel_and_model_access", split=split, signature=signature, checkpoint_sha256=checkpoint_sha,
                      protocol_sha256=protocol["protocol_sha256"], selection_lock_sha256=lock["selection_lock_sha256"],
                      input_bags_sha256=input_sha, required_studies=len(cases), studies=cases, clinical_outcomes_read=False)
        if (out / "access_receipt.json").exists() and json.loads((out / "access_receipt.json").read_text()) != access:
            raise ValueError("Recovery input/source/checkpoint binding differs")
        write(out / "access_receipt.json", access)
        attempts = list(out.glob("attempt_*.json"))
        if len(attempts) > protocol["runtime_budget"]["max_explicit_recovery_attempts"]:
            raise RuntimeError("The single authorized exact recovery was exhausted")
        budget = 300 if smoke else 10800
        spent = sum(json.loads(p.read_text()).get("seconds", budget) for p in attempts)
        if budget-spent <= 0:
            raise TimeoutError("The cumulative inference budget is exhausted before model/video access")
        attempt_path = out / f"attempt_{len(attempts):02d}.json"
        started = time.monotonic()
        write(attempt_path, dict(state="running", pid=os.getpid(), split=split))
        import wandb
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step5-physiology", name=out.name,
                         job_type="train-parity-smoke" if smoke else "fixed-warm-control-inference", dir=str(out),
                         config=dict(protocol_sha256=protocol["protocol_sha256"], checkpoint_sha256=checkpoint_sha,
                                     source_sha256=protocol["source_sha256"], required_studies=len(cases),
                                     engineering_smoke_only=smoke, clinical_outcomes_read=False, target_gates_claimed=False))
        (out / "wandb_url.txt").write_text(run.url+"\n")
        try:
            _predict(a, protocol, lock, cases, signature, out, smoke, started, budget-spent, run)
            write(attempt_path, dict(state="complete", pid=os.getpid(), seconds=time.monotonic()-started, split=split))
            run.finish()
        except BaseException as exc:
            write(attempt_path, dict(state="failed", pid=os.getpid(), seconds=time.monotonic()-started, split=split, error=repr(exc)))
            run.summary.update(dict(state="failed", error=repr(exc), target_gates_claimed=False))
            run.finish(exit_code=1)
            raise


def _predict(a, protocol, lock, cases, signature, out, smoke, started, budget, run):
    runtime = activate_runtime(protocol)
    from integrated_cache import memory_limit
    memory_limit(a.device, 8)
    torch.set_num_threads(4)
    model_args = SimpleNamespace(**protocol["forward"], checkpoint=lock["selected"]["checkpoint"], device=a.device,
                                 train_blocks=0, decoder_variant="v1")
    store = shared.StudyOutputs(out / "studies", signature)
    missing = [c for c in cases if store.read(c) is None]
    model, lineage, cfg = runtime.load_model(model_args)
    if tuple(model.groups) != shared.GROUPS or not cfg or cfg["geometry_dim"] != 38:
        raise ValueError("Warm checkpoint must contain the exact all18 body and its fitted geometry38 pressure head")
    model.eval()
    options = dict(batch_size=1, collate_fn=shared.one, num_workers=a.workers,
                   generator=torch.Generator().manual_seed(0), worker_init_fn=shared.worker_init)
    if a.workers:
        options.update(multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=1, timeout=180)
    loader = DataLoader(RawWarmBags(missing, protocol), **options)
    write(out / "manifest.json", dict(state="running", signature=signature, split="train" if smoke else "test", required_studies=len(cases)))
    with torch.inference_mode():
        for case, sample in zip(missing, loader, strict=True):
            if time.monotonic()-started > budget:
                raise TimeoutError("Bounded warm control wall budget exceeded; exact study commits retained")
            tick = time.monotonic()
            result = runtime.measured_forward(model, sample["clips"], model_args)
            values = output_values(model, result)
            if set(values) != set(protocol["required_outputs"]):
                raise ValueError("Pressure outputs or all18 stenosis heads were dropped")
            audit = dict(StudyInstanceUID=sample["uid"], full_views=len(sample["clips"]), own_mask_crops=len(result["crop_specs"]),
                         encoder_passes=result["encoder_passes"], measured_encoder_calls=result["measured_encoder_calls"],
                         video_provenance=json.dumps(sample["video_provenance"]), seconds=time.monotonic()-tick,
                         peak_allocated_gib=torch.cuda.max_memory_allocated(a.device)/1024**3)
            store.save(case, values, audit)
            if not (out / "own_masks.png").exists():
                runtime.study_mask_image(result, sample["clips"][0], out / "own_masks.png")
                import wandb
                run.log({"own_masks":wandb.Image(str(out / "own_masks.png"))})
            if len(list((out / "studies").glob("*.json"))) % 25 == 0:
                print(json.dumps(dict(committed=len(list((out / "studies").glob("*.json"))), required=len(cases), seconds=time.monotonic()-started)), flush=True)
            del result
    frame, audit = store.complete(cases)
    require_pressure(frame, protocol)
    parity = False
    if smoke:
        # Exercise the previous raw-validation loader independently, sequentially
        # to retain the same cap. It loads the same self-contained checkpoint.
        del model
        torch.cuda.empty_cache()
        reference = importlib.import_module("physiology_finetune_v2")
        model, reference_cfg, reference_payload = reference.load_integrated(model_args.checkpoint, a.device, geometry_dim=38)
        del reference_payload
        model.eval()
        comparisons = []
        with torch.inference_mode():
            for case in cases:
                if time.monotonic()-started > budget:
                    raise TimeoutError("TRAIN parity smoke exceeded its fixed five-minute budget")
                sample = RawWarmBags([case], protocol)[0]
                result = runtime.measured_forward(model, sample["clips"], model_args)
                expected = frame.loc[str(case["StudyInstanceUID"])].to_dict()
                actual = output_values(model, result)
                equal = all(actual[k] == expected[k] for k in protocol["required_outputs"])
                comparisons.append(dict(views=len(case["FileNames"]), bitwise_equal=equal, measured_encoder_calls=result["measured_encoder_calls"]))
                if not equal:
                    raise ValueError("Label-free frontend differs from the actual previous raw-validation checkpoint loader")
                del result
        parity = all(q["bitwise_equal"] for q in comparisons) and reference_cfg == cfg
        write(out / "loader_parity.json", dict(state="complete", exact_all40_outputs=parity, cases=comparisons,
                                               reference="actual frozen physiology_finetune_v2.load_integrated", clinical_outcomes_read=False))
    path = out / ("train_predictions.parquet" if smoke else "test_predictions.parquet")
    frame.to_parquet(path.with_suffix(".partial.parquet"))
    path.with_suffix(".partial.parquet").replace(path)
    audit.to_csv(out / "pass_audit.csv", index=False)
    manifest = runtime.write_complete_manifest(out / "manifest.json", path, audit, model_args.checkpoint,
                    protocol["input_protocol"], lineage=lineage, split="train" if smoke else "test",
                    base=dict(protocol_sha256=protocol["protocol_sha256"], selection_lock_sha256=lock["selection_lock_sha256"],
                              model_source_sha256=protocol["source_sha256"], entrypoint_sha256=protocol["entrypoint_sha256"],
                              raw_bags_sha256=sha(protocol["train_smoke_bags"] if smoke else protocol["raw_bags"]),
                              required_studies=len(cases), experiment_role="train_engineering_parity" if smoke else protocol["experiment_role"],
                              engineering_smoke_only=smoke, reference_loader_bitwise_parity=parity if smoke else None,
                              max_measured_encoder_calls=int(audit.measured_encoder_calls.max()),
                              peak_allocated_gib=float(audit.peak_allocated_gib.max()), seconds_this_invocation=time.monotonic()-started,
                              all18_and_both_pressure_endpoints_emitted=True, clinical_outcomes_read=False,
                              combined_goal_certified=False, test_metrics_computed=False, pressure_timing_verified=False,
                              ssl_ancestry_audit_complete=False, no_final_candidate_selection_from_test=True))
    import wandb
    run.log({"runtime/studies":len(frame), "runtime/actual_encoder_calls_max":int(audit.measured_encoder_calls.max()),
             "runtime/peak_allocated_gib":float(audit.peak_allocated_gib.max()), "runtime/seconds":time.monotonic()-started,
             "own_masks":wandb.Image(str(out / "own_masks.png"))})
    run.summary.update(dict(reference_loader_bitwise_parity=parity if smoke else None, target_gates_claimed=False,
                            all40_outputs_emitted=True, fixed_studies=len(frame), clinical_outcomes_read=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "smoke", "predict")); p.add_argument("--out", required=True)
    p.add_argument("--validation", default="physiology_raw_validation_v2"); p.add_argument("--training", default="physiology_integrated_canonical_mixed_v1")
    p.add_argument("--raw-protocol", default="physiology_raw_input_protocol_v2")
    p.add_argument("--training-bags", default="../cohorts/raw_trainval_readable_cap12_v3/train_bags.json")
    p.add_argument("--protocol"); p.add_argument("--selection-lock"); p.add_argument("--smoke-manifest")
    p.add_argument("--device", default="cuda:2"); p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.command == "prepare":
        prepare(a)
    else:
        if not a.protocol or not a.selection_lock or (a.command == "predict" and not a.smoke_manifest):
            p.error("Runtime requires frozen protocol/selection lock, and predict also requires completed TRAIN parity")
        infer(a, read_protocol(a.protocol), smoke=a.command == "smoke")


if __name__ == "__main__":
    main()
