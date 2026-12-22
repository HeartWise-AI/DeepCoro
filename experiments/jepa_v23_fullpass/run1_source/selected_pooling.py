"""One guarded TRAIN-only pooling diagnostic for the validation-selected model.

Preparation/waiting are CPU-only. The single GPU child can start only after
the unchanged main control, its native-exit receipts, and GPU3 release verify.
No test pixel, outcome, re-selection, retraining or extra encoder call is used.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def sha(path, deadline=None):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("External cumulative300second deadline reached during guards")
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path); temporary = path.with_name(path.name+".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n"); temporary.replace(path)


def ticks(pid):
    raw = Path(f"/proc/{pid}/stat").read_text()
    return int(raw[raw.rfind(")")+2:].split()[19])


def alive(process):
    try:
        raw = Path(f"/proc/{process['pid']}/stat").read_text(); fields = raw[raw.rfind(")")+2:].split()
        return fields[0] != "Z" and int(fields[19]) == process["start_ticks"]
    except (OSError, ValueError, KeyError):
        return False


@contextmanager
def lease(path):
    """Stable inode; stale descriptive metadata can never grant admission."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        handle.seek(0); handle.truncate(); json.dump(dict(pid=os.getpid(), start_ticks=ticks(os.getpid())), handle)
        handle.flush(); os.fsync(handle.fileno())
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def guards(files, deadline=None):
    for path, expected in files.items():
        if sha(path, deadline) != expected:
            raise ValueError(f"Frozen evidence changed: {path}")


def native_receipt(root):
    """Cross-check the actual supervisor/child.wait chain, including its log."""
    root = Path(root); job = read(root/"job.json"); terminal = read(root/"terminal.json")
    child = read(root/"child_process.json"); supervisor = read(root/"supervisor_process.json")
    job_sha = sha(root/"job.json")
    if (not terminal.get("native_returncode_observed") or terminal["returncode"] != 0 or terminal["timed_out"]
            or terminal["job_sha256"] != job_sha or child["job_sha256"] != job_sha
            or supervisor["job_sha256"] != job_sha or terminal["command"] != job["command"]
            or child["command"] != job["command"] or alive(child)
            or sha(root/"output.log") != terminal["output_log_sha256"]):
        raise ValueError("Successful native child.wait receipt and exact command/log chain required")
    guards(job["file_guards"])
    return job, {str(root/name): sha(root/name) for name in ("job.json", "terminal.json", "child_process.json", "supervisor_process.json", "output.log")}


def completion_evidence(config):
    """Hash-only test artifact checks; selection uses its existing val lock."""
    control = Path(config["control"]); state_path = control/"state.json"
    state = read(state_path)
    if state.get("state") != "stenosis_control_evaluation_complete":
        if state.get("state") in ("failed", "requires_review"):
            raise ValueError("Main control failed; diagnostic may not launch")
        return None
    control_config = read(control/"config.json"); protocol = read(config["main_protocol"])
    selection_path = control/"validation_selection.json"; selection = read(selection_path)
    if (selection.get("state") != "validation_selection_locked" or selection["test_used"]
            or selection["protocol_sha256"] != protocol["protocol_sha256"]
            or digest({k:v for k,v in selection.items() if k != "selection_lock_sha256"}) != selection["selection_lock_sha256"]):
        raise ValueError("Real unchanged validation-only selection lock required")
    candidates = selection["candidates"]
    if sorted(r["epoch"] for r in candidates) != [0, 1, 2]:
        raise ValueError("Selection must bind all three declared validation candidates")
    finite = [r for r in candidates if r["raw_validation_distal_mean_r"] is not None and math.isfinite(r["raw_validation_distal_mean_r"])]
    if not finite:
        raise ValueError("No finite predeclared validation candidate")
    chosen = max(finite, key=lambda r:(r["raw_validation_distal_mean_r"], -r["epoch"]))
    if chosen != selection["selected"] or state["selected_checkpoint"] != chosen:
        raise ValueError("Selected model differs from predeclared validation choice/control")
    producer = Path(config["producer_run"]); pointer = read(producer/"resume_state.json")
    process = read(producer/"process.json"); finalizer = read(producer/"finalization_observer/process.json")
    if (alive(process) or pointer["phase"] != "complete" or pointer["epoch"] != 3
            or (finalizer.get("training_pid"),finalizer.get("training_start_ticks")) != (process["pid"],process["start_ticks"])
            or read(producer/"manifest.json").get("state") != "complete"
            or read(producer/"finalization_observer_state.json")["state"] != "reporting_complete"):
        raise ValueError("Producer/finalizer did not finish before control evidence")
    files = {str(state_path):sha(state_path), str(selection_path):sha(selection_path)}
    for path in (producer/"process.json", producer/"resume_state.json", producer/"finalization_observer/process.json",
                 producer/"finalization_observer_state.json", producer/"manifest.json", producer/"best.pt"):
        files[str(path)] = sha(path)
    for row in candidates:
        root = producer/f"epoch_{row['epoch']:02d}_val"
        manifest = read(root/"manifest.json")
        expected = {str(root/"manifest.json"):row["validation_manifest_sha256"], str(root/"val_metrics.csv"):row["validation_metric_sha256"],
                    row["checkpoint"]:row["checkpoint_sha256"], str(root/"val_predictions.parquet"):manifest["runtime"]["predictions_sha256"]}
        if manifest["state"] != "complete" or manifest["checkpoint_sha256"] != row["checkpoint_sha256"]:
            raise ValueError("Candidate validation evidence changed")
        guards(expected); files.update(expected)
    if sha(producer/"best.pt") != chosen["checkpoint_sha256"]:
        raise ValueError("Selected best bytes changed")
    job, chain = native_receipt(control/"jobs/selection"); files.update(chain)
    if "lock-selection" not in job["command"] or str(selection_path) not in job["command"]:
        raise ValueError("Selection receipt belongs to another operation")
    successful = []
    spent = 0.
    for attempt in (0, 1):
        root = control/f"jobs/inference_{attempt:02d}"
        if not (root/"terminal.json").exists():
            continue
        terminal = read(root/"terminal.json"); spent += terminal["seconds"]
        if terminal["returncode"] == 0:
            job, chain = native_receipt(root); files.update(chain); successful.append(attempt)
            if "predict" not in job["command"] or str(selection_path) not in job["command"] or "cuda:3" not in job["command"]:
                raise ValueError("Inference receipt belongs to another selected model/device")
    if len(successful) != 1 or spent > control_config["total_prediction_recovery_budget_seconds"]:
        raise ValueError("Main inference has no unique authentic success within its bounded budget")
    job, chain = native_receipt(control/"jobs/canonical_comparison"); files.update(chain)
    if "benchmark_study.py" not in Path(job["command"][1]).name:
        raise ValueError("Canonical comparison receipt belongs to another operation")
    predictions = control/"predictions/test_predictions.parquet"; manifest_path = control/"predictions/manifest.json"
    manifest = read(manifest_path)
    if (manifest["state"] != "complete" or manifest["checkpoint_sha256"] != chosen["checkpoint_sha256"]
            or manifest["selection_lock_sha256"] != selection["selection_lock_sha256"]
            or manifest["protocol_sha256"] != protocol["protocol_sha256"]
            or sha(predictions) != state["prediction_sha256"] or sha(predictions) != manifest["runtime"]["predictions_sha256"]
            or len(manifest["studies"]) != protocol["fixed_pre_exclusion_studies"]
            or sha(control/"canonical_comparison/summary.json") != state["canonical_summary_sha256"]):
        raise ValueError("Completed inference/comparison artifact hashes changed")
    audit_path = control/"predictions/test_pass_audit.csv"
    with audit_path.open() as stream:
        audit = list(csv.DictReader(stream))
    if ([r["StudyInstanceUID"] for r in audit] != [str(r["StudyInstanceUID"]) for r in manifest["studies"]]
            or any(int(r["measured_encoder_calls"]) not in (1, 2) or r["measured_encoder_calls"] != r["encoder_passes"] for r in audit)):
        raise ValueError("Main inference's actual call/coverage audit changed")
    for path in (manifest_path, predictions, audit_path, control/"canonical_comparison/summary.json"):
        files[str(path)] = sha(path)
    return dict(state="selected_control_artifacts_bound", selected=chosen, selection=str(selection_path),
                selection_lock_sha256=selection["selection_lock_sha256"], file_guards=files,
                no_new_selection=True, test_pixels_or_outcomes_used=False, diagnostic_split="train")


def gpu_inventory_safe(config, gpu_uuid, free_mib, applications):
    if free_mib < 10*1024:
        return False
    for app in applications:
        if app["gpu_uuid"] == gpu_uuid:
            legacy = config["allowed_legacy_gpu3"]
            if app["pid"] != legacy["pid"] or not alive(legacy):
                return False
    return True


def gpu_safe(config):
    row = subprocess.check_output(["nvidia-smi", "-i", "3", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"], text=True).strip().split(",")
    lines = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader,nounits"], text=True)
    apps = [dict(pid=int(r.split(",")[0]), gpu_uuid=r.split(",")[1].strip()) for r in lines.splitlines() if r.strip()]
    return gpu_inventory_safe(config, row[0].strip(), float(row[1]), apps)


def trace_forward(model, clips, args, runtime):
    from diagnose_integrated_pooling import PoolingTrace
    with PoolingTrace(model, args.crop_res) as capture:
        result = runtime.measured_forward(model, clips, args)
    return result, capture


def run_worker(config, binding, out):
    """Exactly one traced model forward per TRAIN bag; no parity re-forward."""
    import importlib
    from types import SimpleNamespace
    import numpy as np
    import pandas as pd
    import torch
    import wandb
    import diagnose_integrated_pooling as helper
    import infer_integrated_frozen_bags as frontend
    guards(config["file_guards"]); guards(binding["file_guards"])
    protocol = frontend.read_protocol(config["main_protocol"])
    runtime = frontend.activate_runtime(protocol)
    data = importlib.import_module("integrated_data"); model_source = importlib.import_module("integrated_model")
    importlib.import_module("integrated_cache").memory_limit("cuda:3", 8)
    torch.set_num_threads(4)
    producer_config = read(Path(config["producer_run"])/"run_config.json")
    cases = helper.verify_training(producer_config, config["training_inputs"])
    if [len(c["FileNames"]) for c in cases] != [1, 3, 6, 12]:
        raise ValueError("The four exact TRAIN bag shapes changed")
    args = SimpleNamespace(**{k:v for k,v in protocol["forward"].items() if k in ("full_res", "crop_res", "max_views", "crops_per_group")},
                           checkpoint=binding["selected"]["checkpoint"], device="cuda:3", train_blocks=0, decoder_variant="multilayer_v2")
    out.mkdir(parents=True, exist_ok=True)
    if list(out.glob("train_case_*")) or (out/"manifest.json").exists():
        raise FileExistsError("One-shot diagnostic artifacts cannot be rerun or overwritten")
    atomic(out/"access_receipt.json", dict(split="train", studies=cases, checkpoint_sha256=binding["selected"]["checkpoint_sha256"],
           selection_lock_sha256=binding["selection_lock_sha256"], source_sha256=config["model_source_sha256"],
           test_or_validation_pixels_or_outcomes_read=False, before_model_and_pixels=True))
    session = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step3-seg-aware", name=out.parent.name,
                         job_type="selected-train-pooling", dir=str(out), settings=wandb.Settings(x_disable_stats=True),
                         config=dict(checkpoint_sha256=binding["selected"]["checkpoint_sha256"], selection_lock_sha256=binding["selection_lock_sha256"],
                                     source_sha256=config["model_source_sha256"], diagnostic_source_sha256=config["source_sha256"],
                                     repo_commit=config["repo_commit"], split="train", extra_encoder_calls=0, causal_attribution=False))
    (out/"wandb_url.txt").write_text(session.url+"\n")
    model, _, _ = runtime.load_model(args); model.eval()
    rows, audits, predictions = [], [], []
    for index, case in enumerate(cases):
        loaded = [data.load_video_clip(f, return_metadata=True) for f in case["FileNames"]]
        clips, provenance = [v[0] for v in loaded], [v[1] for v in loaded]
        with torch.inference_mode():
            result, capture = trace_forward(model, clips, args, runtime)
        trace = capture.extract(result, model_source.SEGMENT_CLASSES)
        if trace["encoder_calls"] != result["measured_encoder_calls"]:
            raise ValueError("Actual measured encoder counts differ")
        folder = out/f"train_case_{index:02d}"; folder.mkdir()
        np.savez_compressed(folder/"pooling_arrays.npz", full_mask_coefficients=trace["full_mask_coefficients"].numpy(),
                            **{f"crop_softmax_{i:02d}":w.numpy() for i,w in trace["crop_softmax_weights"].items()})
        rows.extend(dict(case_index=index, **r) for r in trace["instance_rows"])
        predictions.append(dict(StudyInstanceUID=str(case["StudyInstanceUID"]), **{f"{g}_{s}":float(v) for s, vals in (("sev",result["severity"]),("bin",result["binary_probability"])) for g,v in zip(model.groups, vals.float().cpu())}))
        for group in config["groups_to_plot"]:
            helper.plot_group(folder/f"pooling_{group}.png", group, result, trace, clips, provenance, model_source)
        audits.append(dict(StudyInstanceUID=str(case["StudyInstanceUID"]), FileNames=case["FileNames"], video_provenance=provenance,
                           measured_encoder_calls=trace["encoder_calls"], reported_encoder_calls=result["encoder_passes"],
                           full_views=len(clips), own_crops=len(result["crop_specs"]),
                           native_crop_boxes=[dict(video_index=s.video, group_index=s.group, boxes=s.boxes.cpu().tolist()) for s in result["crop_specs"]],
                           peak_allocated_gib=torch.cuda.max_memory_allocated("cuda:3")/1024**3))
        del result
    frame = pd.DataFrame(rows); frame.to_csv(out/"all18_instance_weights.csv", index=False)
    pd.DataFrame(predictions).set_index("StudyInstanceUID").to_parquet(out/"train_predictions.parquet")
    session.log({"pooling/instance_weights":wandb.Table(dataframe=frame), "pooling/max_actual_encoder_calls":max(r["measured_encoder_calls"] for r in audits),
                 **{f"pooling/train_{i:02d}_{g}":wandb.Image(str(out/f"train_case_{i:02d}"/f"pooling_{g}.png")) for i in range(4) for g in config["groups_to_plot"]}})
    session.summary.update(dict(split="train", selected_bundle_only=True, additional_encoder_calls=0, CPU_trace_prediction_parity_contract=True,
                                actual_GPU_untraced_replay_performed=False, causal_attribution=False, target_gates_claimed=False))
    session.finish()
    guards(binding["file_guards"]); guards(config["file_guards"])
    artifacts = {str(p.relative_to(out)):sha(p) for p in out.rglob("*") if p.is_file() and (p.suffix in (".png", ".npz", ".csv", ".parquet") and "wandb" not in p.parts)}
    atomic(out/"manifest.json", dict(state="complete", split="train", selected_checkpoint=binding["selected"], selection_lock_sha256=binding["selection_lock_sha256"],
           config_sha256=config["config_sha256"], source_sha256=config["source_sha256"], model_source_sha256=config["model_source_sha256"],
           studies=audits, artifacts=artifacts, actual_encoder_calls=[r["measured_encoder_calls"] for r in audits], extra_encoder_calls=0,
           test_or_validation_pixels_or_outcomes_read=False, causal_attribution=False, target_gates_claimed=False,
           limitation="Routing weights are not causal attributions; full-view projection also receives global features; four TRAIN bags are qualitative diagnostics"))


def supervise(job_path):
    root = Path(job_path).parent; started = time.monotonic()
    with lease(root/"supervisor.lock"):
        if (root/"terminal.json").exists():
            raise FileExistsError("Native terminal receipt is immutable")
        job = read(job_path); wall = float(job.get("cumulative_wall_seconds", 300))
        if not 0 < wall <= 300:
            raise ValueError("Supervisor budget must be positive and no greater than300seconds")
        deadline = started+wall; process = None; timed_out = False
        try:
            guards(job["file_guards"], deadline)
            with (root/"output.log").open("a") as log:
                process = subprocess.Popen(job["command"], cwd=job["cwd"], env=dict(os.environ, **job["environment"]), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                atomic(root/"child_process.json", dict(pid=process.pid, start_ticks=ticks(process.pid), command=job["command"], job_sha256=sha(job_path)))
                try:
                    code = process.wait(timeout=max(.01, deadline-time.monotonic()-.5))
                except subprocess.TimeoutExpired:
                    timed_out = True; os.killpg(process.pid, signal.SIGKILL); code = process.wait()
            seconds = time.monotonic()-started
            atomic(root/"terminal.json", dict(native_returncode_observed=True, returncode=code, timed_out=timed_out or seconds>wall,
                   seconds=seconds, job_sha256=sha(job_path), command=job["command"], output_log_sha256=sha(root/"output.log")))
        except BaseException as exc:
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL); process.wait()
            if not (root/"terminal.json").exists():
                atomic(root/"terminal.json", dict(native_returncode_observed=False, error=repr(exc), seconds=time.monotonic()-started, job_sha256=sha(job_path)))
            raise


def verify_config(path, expected):
    if sha(path) != expected:
        raise ValueError("Frozen selected-diagnostic config changed")
    config = read(path); guards(config["file_guards"])
    return {**config, "config_sha256":expected}


def require_supervised_worker(config):
    """The GPU entrypoint cannot bypass its external one-shot supervisor."""
    root = Path(config["out"])/"job"
    if not (root/"job.json").exists():
        raise ValueError("GPU diagnostic requires its admitted external supervisor")
    deadline = time.monotonic()+2
    while not all((root/name).exists() for name in ("child_process.json", "supervisor_process.json")):
        if time.monotonic() >= deadline:
            raise ValueError("Supervisor admission records were not committed")
        time.sleep(.01)
    child, parent, job = read(root/"child_process.json"),read(root/"supervisor_process.json"),read(root/"job.json")
    identity = (child["pid"],child["start_ticks"])
    if (identity != (os.getpid(),ticks(os.getpid())) or parent["pid"] != os.getppid() or not alive(parent)
            or child["job_sha256"] != sha(root/"job.json") or parent["job_sha256"] != sha(root/"job.json")
            or child["command"] != job["command"] or job["cumulative_wall_seconds"] != 300 or job["maximum_attempts"] != 1):
        raise ValueError("Worker is not the exact externally supervised one-shot child")


def watch(config_path, expected):
    config = verify_config(config_path, expected); out = Path(config["out"])
    with lease(out/"observer.lock"):
        try:
            job_root = out/"job"; binding_path = out/"completion_binding.json"
            while not (job_root/"job.json").exists():
                guards(config["file_guards"])
                binding = completion_evidence(config)
                if binding is None:
                    atomic(out/"state.json", dict(state="awaiting_successful_main_control", GPU_diagnostic_started=False)); time.sleep(30); continue
                if binding_path.exists():
                    if read(binding_path) != binding:
                        raise ValueError("Completed control/selection artifacts changed after binding")
                else:
                    atomic(binding_path, binding)
                if not gpu_safe(config):
                    atomic(out/"state.json", dict(state="awaiting_gpu3_release", GPU_diagnostic_started=False)); time.sleep(30); continue
                guards(binding["file_guards"])
                job_root.mkdir()
                command = [sys.executable, str(Path(config["source"])/"selected_pooling.py"), "run", "--config", str(config_path), "--expected-config-sha256", expected]
                job = dict(command=command, cwd=config["source"], environment={"PYTHONDONTWRITEBYTECODE":"1", "OMP_NUM_THREADS":"4", "MKL_NUM_THREADS":"4", "PYTORCH_CUDA_ALLOC_CONF":"expandable_segments:True"},
                           file_guards={**config["file_guards"], **binding["file_guards"], str(binding_path):sha(binding_path), str(config_path):expected}, cumulative_wall_seconds=300, maximum_attempts=1)
                atomic(job_root/"job.json", job)
                with (job_root/"supervisor.log").open("a") as log:
                    process = subprocess.Popen([sys.executable, str(Path(config["source"])/"selected_pooling.py"), "supervise", "--job", str(job_root/"job.json")], cwd=config["source"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                atomic(job_root/"supervisor_process.json", dict(pid=process.pid, start_ticks=ticks(process.pid), job_sha256=sha(job_root/"job.json")))
            while not (job_root/"terminal.json").exists():
                if not (job_root/"supervisor_process.json").exists() or not alive(read(job_root/"supervisor_process.json")):
                    raise RuntimeError("One-shot supervisor missing without native receipt; never automatically relaunch")
                atomic(out/"state.json", dict(state="waiting_for_one_shot_diagnostic", GPU_diagnostic_started=True)); time.sleep(5)
            terminal = read(job_root/"terminal.json")
            if not terminal.get("native_returncode_observed") or terminal["returncode"] != 0 or terminal["timed_out"] or terminal["seconds"]>300:
                raise RuntimeError("Selected diagnostic did not finish its one-shot300second native-exit budget")
            native_receipt(job_root)
            guards(config["file_guards"]); guards(read(binding_path)["file_guards"])
            manifest = read(out/"outputs/manifest.json")
            if manifest["state"] != "complete" or manifest["split"] != "train" or manifest["config_sha256"] != expected or len(manifest["studies"]) != 4:
                raise ValueError("Selected diagnostic lacks exact committed TRAIN coverage")
            if [r["full_views"] for r in manifest["studies"]] != [1,3,6,12] or any(c not in (1,2) for c in manifest["actual_encoder_calls"]):
                raise ValueError("Diagnostic input/pass protocol changed")
            guards({str(out/"outputs"/p):v for p,v in manifest["artifacts"].items()})
            atomic(out/"state.json", dict(state="selected_train_pooling_complete", manifest_sha256=sha(out/"outputs/manifest.json"), native_terminal_sha256=sha(job_root/"terminal.json"),
                   selected_checkpoint=manifest["selected_checkpoint"], wandb_url=(out/"outputs/wandb_url.txt").read_text().strip(), test_pixels_or_outcomes_used=False, target_gates_claimed=False))
        except BaseException as exc:
            atomic(out/"state.json", dict(state="requires_review", error=repr(exc), automatic_relaunch=False)); raise


def prepare(out, launch=False, contracts_report=None):
    import shutil
    here = Path(__file__).resolve().parent; out = Path(out).resolve()
    if out.exists():
        raise FileExistsError("Selected-pooling plans are immutable; choose another version")
    if contracts_report is None:
        raise ValueError("A completed exact-source CPU contract report is required before arming")
    contract = read(contracts_report)
    if not contract.get("passed") or contract["code_sha256"] != sha(__file__) or contract["tests_sha256"] != sha(here.parents[1]/"tests/test_selected_pooling.py"):
        raise ValueError("CPU contract evidence does not bind this exact source/test version")
    control = here/"integrated_control_eval_observer_v1"; main = read(control/"config.json"); protocol = read(main["protocol"])
    producer = Path(main["producer_run"]); producer_config = read(producer/"run_config.json")
    train = here/"integrated_final_inference_training_smoke_v1/training_inputs.json"
    cases = read(train)["studies"]; full_train = Path(producer_config["readability_root"])/"train_bags.json"
    mapping = {str(r["StudyInstanceUID"]):r["FileNames"] for r in read(full_train)["studies"]}
    if read(train)["split"] != "train" or [len(r["FileNames"]) for r in cases] != [1,3,6,12] or any(mapping.get(str(r["StudyInstanceUID"])) != r["FileNames"] for r in cases):
        raise ValueError("Existing exact four TRAIN bags changed")
    out.mkdir(); source = out/"source"; source.mkdir()
    for source_path in (Path(__file__), here/"integrated_pooling_diagnostics_v1/source/diagnose_integrated_pooling.py", Path(protocol["entrypoint"])):
        shutil.copy2(source_path, source/source_path.name)
    shutil.copy2(here.parents[1]/"tests/test_selected_pooling.py", source/"test_selected_pooling.py")
    source_manifest = {p.name:sha(p) for p in sorted(source.glob("*.py"))}; atomic(source/"manifest.json", source_manifest)
    shutil.copy2(contracts_report, out/"cpu_contracts.json")
    fixed = {str(p):sha(p) for p in source.iterdir() if p.is_file()}
    for p in (control/"config.json", Path(main["protocol"]), producer/"run_config.json", Path(protocol["producer_source"])/"snapshot_manifest.json", train, full_train, out/"cpu_contracts.json"):
        fixed[str(p)] = sha(p)
    try: legacy_ticks = ticks(1511102)
    except OSError: legacy_ticks = 0  # An exited legacy PID can never authorize a reused process.
    legacy = dict(pid=1511102, start_ticks=legacy_ticks)
    config = dict(schema="deepcoro.selected_train_pooling.v1", out=str(out), source=str(source), source_sha256=sha(source/"manifest.json"),
                  producer_run=str(producer), model_source_sha256=protocol["producer_source_sha256"], main_protocol=main["protocol"],
                  control=str(control), training_inputs=str(train), allowed_legacy_gpu3=legacy, file_guards=fixed,
                  repo_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=here,text=True).strip(),
                  groups_to_plot=["dist_lad","dist_lcx","pda","posterolateral"], GPU="cuda:3", allocator_cap_gib=8,
                  cumulative_external_wall_seconds=300, maximum_attempts=1, no_extra_encoder_calls=True, no_new_selection=True,
                  CPU_contracts=contract,
                  allocation_order="Root grants selected TRAIN pooling priority before any future head-only cuda3 extraction; head-only is not armed/authorized before selected-body review",
                  limitations=["Four TRAIN bags are qualitative examples", "Routing weights are not causal pixel attribution", "No clinical gate/pressure certification", "No actual GPU untraced parity replay; CPU bitwise contract only"])
    atomic(out/"config.json", config); config_sha = sha(out/"config.json")
    atomic(out/"state.json", dict(state="prepared_cpu_only", GPU_diagnostic_started=False))
    if launch:
        command = [sys.executable,str(source/"selected_pooling.py"),"watch","--config",str(out/"config.json"),"--expected-config-sha256",config_sha]
        with (out/"observer.log").open("a") as log:
            process = subprocess.Popen(command, cwd=source, env=dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        atomic(out/"process.json", dict(pid=process.pid,start_ticks=ticks(process.pid),command=command,config_sha256=config_sha,source_sha256=config["source_sha256"],GPU_diagnostic_started=False))
    print(json.dumps(dict(out=str(out), config_sha256=config_sha, source_sha256=config["source_sha256"], process=read(out/"process.json") if launch else None),indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("command", choices=("prepare","watch","supervise","run"))
    parser.add_argument("--out"); parser.add_argument("--launch",action="store_true"); parser.add_argument("--config"); parser.add_argument("--expected-config-sha256"); parser.add_argument("--job")
    parser.add_argument("--contracts-report")
    args = parser.parse_args()
    if args.command == "prepare": prepare(args.out,args.launch,args.contracts_report)
    elif args.command == "watch": watch(args.config,args.expected_config_sha256)
    elif args.command == "supervise": supervise(args.job)
    else:
        config = verify_config(args.config,args.expected_config_sha256); root = Path(config["out"])
        require_supervised_worker(config)
        with lease(root/"outputs/worker.lock"):
            binding = read(root/"completion_binding.json")
            if completion_evidence(config) != binding or not gpu_safe(config):
                raise ValueError("Successful unchanged control evidence and exclusive GPU3 release required at child admission")
            try: run_worker(config,binding,root/"outputs")
            except BaseException as exc:
                atomic(root/"outputs/failure.json",dict(error=repr(exc),test_pixels_or_outcomes_used=False)); raise


if __name__ == "__main__": main()
