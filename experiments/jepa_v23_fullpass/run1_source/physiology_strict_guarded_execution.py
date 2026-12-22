# Operational successor of the immutable strict dispatcher. The only executed
# differences are proof guards, explicit argv wrapping, and runtime attribution.
"""Freeze and supervise resumable strict pressure CV; prepare never trains.

Each outer fold starts from one clean SSL/ARCADE bundle. Three epochs select on
its fixed inner validation only. Failed/interrupted folds resume optimizer,
RNG and case cursor with unchanged source/data/recipe fingerprints. No fixed
test inference and no averaging of fold models occurs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd

from physiology_raw_protocol_v2 import make_execution_snapshot, sha, write_json


def prepare(a):
    prior, out = Path(a.prior).resolve(), Path(a.out).resolve()
    out.mkdir()
    m = json.loads((prior / "manifest.json").read_text())
    for f in m["folds"]:
        folder = out / f"fold_{f['fold']}"
        folder.mkdir()
        for name, digest in f["membership_sha256"].items():
            path = prior / folder.name / f"{name}_studies.parquet"
            assert sha(path) == digest
            shutil.copy2(path, folder / path.name)
    shutil.copy2(prior / "input_protocol.json", out / "input_protocol.json")
    snapshot, hashes = make_execution_snapshot(out)
    budget = json.loads(Path("physiology_strict_smoke_v1/measured_cv_budget.json").read_text())
    resume_check=json.loads(Path("physiology_resume_checks.json").read_text())
    phase_check=json.loads(Path("physiology_phase_checks.json").read_text())
    gpu_check=json.loads(Path("physiology_strict_resume_integration_v1/process.json").read_text())
    assert resume_check["status"]==phase_check["status"]=="passed" and gpu_check["status"]=="complete"
    for source in ("physiology_strict_resumable.py","physiology_resume.py"):
        assert sha(source)==sha(Path("physiology_strict_resume_integration_v1/execution_snapshot/step3")/source)
    plan = {**m, "state": "prepared_no_training_launched", "source_memberships": str(prior),
            "source_memberships_sha256": sha(prior / "manifest.json"),
            "execution_snapshot": str(snapshot), "execution_source_hashes_sha256": sha(out / "execution_source_hashes.json"),
            "python_sources": len(hashes), "resumable_trainer": "physiology_strict_resumable.py",
            "resume": {"schema": "strict-pressure-resume-v1", "optimizer": True, "model": True,
                       "python_numpy_torch_rng": True, "cuda_rng_selected_device_only": True,
                       "cursor": "optimizer-update boundary", "checkpoint_every_updates": 25,
                       "maximum_replayed_cases_after_interruption": 200,
                       "stateless_augmentation": "seed/epoch/StudyUID", "epoch_order": "dedicated seeded torch generator",
                       "source_data_recipe_guard": True, "retained_intermediate_states": 2,
                       "all_epoch_models_and_inner_val_predictions_retained": True,
                       "cpu_exact_recovery_checks": str(Path("physiology_resume_checks.json").resolve()),
                       "full_trainer_gpu_resume_integration_checked": True,
                       "gpu_check_sha256":sha("physiology_strict_resume_integration_v1/process.json"),
                       "cpu_checks_sha256":sha("physiology_resume_checks.json")},
            "terminal_supervision": "per-phase exit code, committed completion markers, source/data/weight/prediction hashes and literal ordered bags; only owned process groups are terminated on timeout/signal",
            "terminal_supervisor_checks_sha256":sha("physiology_phase_checks.json"),
            "measured_budget": budget, "proposed_devices": a.devices.split(","),
            "memory_cap_gib": 16, "fit_phase_timeout_hours": 6,
            "proposed_launch_command": [sys.executable, str(snapshot / "step3/physiology_strict_execution.py"), "run", "--out", str(out),
                                         "--cohort", str(Path(a.cohort).resolve()), "--devices", a.devices],
            "fixed_test_evaluated": False, "control_only": True, "no_accuracy_gate_claim": True,
            "remaining_feasibility_limitations": ["Pre-PCI pressure timing and wire coordinates remain unverified.",
                                                  "Twenty-four generic-ID SSL videos remain unresolved; ARCADE patient identifiers are unavailable.",
                                                  "The control does not replace a single candidate evaluated against both all18 and FFR requirements."]}
    write_json(out / "manifest.json", plan)
    print(json.dumps(plan, indent=2))


def verify_predictions(folder, prefix, cases, checkpoint_sha):
    manifest = json.loads((folder / f"{prefix}_manifest.json").read_text())
    assert manifest["state"] == "complete" and manifest["checkpoint_sha256"] == checkpoint_sha
    assert sha(manifest["runtime"]["prediction_path"]) == manifest["runtime"]["predictions_sha256"]
    expected = {r.uid: list(r.files) for r in cases.itertuples()}
    assert {r["StudyInstanceUID"]: r["FileNames"] for r in manifest["studies"]} == expected
    pred = pd.read_parquet(folder / f"{prefix}_wide_predictions.parquet")
    assert pred.index.is_unique and set(pred.index) == set(expected)
    assert np.isfinite(pred.to_numpy(float)).all()


def process_ticks(pid):
    try:return Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]
    except FileNotFoundError:return None


class AdoptedSupervisor:
    def __init__(self,pid,start):self.pid,self.start=pid,start
    def poll(self):return None if process_ticks(self.pid)==self.start else 0


def load_operational_runtime(path):
    path=Path(path).resolve();runtime=json.loads(path.read_text())
    if runtime["scope"]!="discarded_checkpoint_constructor_math_only":
        raise ValueError("Unexpected operational recovery scope")
    for file,digest in runtime["file_guards"].items():
        if sha(file)!=digest:raise ValueError("Pinned constructor recovery source/proof changed")
    if not json.loads(Path(runtime["cpu_checks"]).read_text())["passed"]:
        raise ValueError("Full real-model CPU equivalence is required")
    smoke=json.loads(Path(runtime["gpu_parity"]).read_text())
    terminal=json.loads(Path(runtime["gpu_parity_terminal"]).read_text())
    if (smoke["state"]!="complete" or not smoke["all40_outputs_bitwise_equal"] or smoke["actual_encoder_calls_max"]>2
        or terminal["status"]!="complete" or terminal["exit_code"]!=0 or terminal["timed_out"] or terminal["signal"] is not None):
        raise ValueError("Actual TRAIN parity and authentic successful terminal receipt are required")
    return path,runtime


def wrap_model_command(command,runtime_path,runtime):
    command=list(command)
    if len(command)>1 and Path(command[1]).resolve()==Path(runtime["model_entrypoint"]).resolve():
        if len(command)<3 or command[2] not in ("train","evaluate"):
            raise ValueError("Only unchanged strict train/evaluate commands may use the constructor guard")
        return [command[0],runtime["guarded_entrypoint"],"--entrypoint",command[1],"--runtime-manifest",str(runtime_path),*command[2:]]
    return command


def run(a):
    runtime_path,runtime=load_operational_runtime(a.runtime_manifest)
    out = Path(a.out).resolve()
    m = json.loads((out / "manifest.json").read_text())
    snapshot = Path(m["execution_snapshot"])
    assert sha(out / "execution_source_hashes.json") == m["execution_source_hashes_sha256"]
    assert all(sha(snapshot / p) == h for p, h in json.loads((out / "execution_source_hashes.json").read_text()).items())
    assert sha(m["initial_bundle"]) == m["initial_bundle_sha256"]
    assert sha(m["mask_manifest"]) == m["mask_manifest_sha256"]
    assert sha(Path(a.cohort) / "strict_labels.parquet") == m["labels_sha256"]
    devices = a.devices.split(",")
    if devices != m["proposed_devices"]:
        raise ValueError("Resume on the fixed device schedule; a changed schedule needs a new reviewed plan")
    if (out / "complete.json").exists():
        raise RuntimeError("Strict CV already completed; do not duplicate model fitting or outer inference")
    import fcntl
    lock_file = open(out / "supervisor.lock", "w")
    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = dict(status="running", pid=os.getpid(), supervisor_start_ticks=process_ticks(os.getpid()), started_utc=datetime.now(timezone.utc).isoformat(),
                 manifest_sha256=sha(out / "manifest.json"), devices=devices, jobs={}, fixed_test_evaluated=False,
                 operational_runtime_manifest=str(runtime_path),operational_runtime_sha256=sha(runtime_path),
                 learning_data_recipe_source_unchanged=True,explicit_discarded_constructor_guard=True)
    mutex, stop, children = threading.Lock(), threading.Event(), {}
    def record(key, **values):
        with mutex:
            state["jobs"].setdefault(key, {}).update(values)
            write_json(out / "process.json", state)
    def interrupted(signum, frame):
        stop.set()
        with mutex:
            state.update(status="interrupted_resumable", signal=signum)
            for child in children.values():
                if child.poll() is None:
                    try:os.killpg(child.pid, signal.SIGTERM)
                    except ProcessLookupError:pass
            write_json(out / "process.json", state)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(snapshot / "step3"), str(snapshot / "echojepa")])
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "4"
    def phase(key, command, logfile, timeout):
        command=wrap_model_command(command,runtime_path,runtime)
        if stop.is_set():
            raise RuntimeError("Supervisor interrupted; existing resume checkpoints retained")
        started = time.monotonic()
        phases = out/"phase_records"/key;phases.mkdir(parents=True,exist_ok=True)
        old = sorted(phases.glob("attempt_*_terminal.json"))
        active = None
        if old:
            previous = json.loads(old[-1].read_text())
            if previous["status"]=="running":
                without_resume=lambda x:[v for v in x if v!="--resume-latest"]
                assert without_resume(previous["command"])==without_resume(command)
                if process_ticks(previous["supervisor_pid"])!=previous["supervisor_start_ticks"]:
                    raise RuntimeError("Prior phase lost its terminal supervisor; preserve its model and inspect rather than duplicate")
                active=old[-1]
        child=None
        if active is None:
            attempt=len(old);active=phases/f"attempt_{attempt:03d}_terminal.json"
            spec=phases/f"attempt_{attempt:03d}_spec.json"
            write_json(spec,dict(command=command,record=str(active),log=str(logfile),timeout_seconds=timeout))
            child=subprocess.Popen([sys.executable,str(snapshot/"step3/physiology_phase_supervisor.py"),"--spec",str(spec)],
                                   stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env=env,start_new_session=True)
            with mutex:children[key]=child
            record(key,status="running",supervisor_pid=child.pid,argv=command,terminal_record=str(active),started_utc=datetime.now(timezone.utc).isoformat())
        else:
            with mutex:children[key]=AdoptedSupervisor(previous["supervisor_pid"],previous["supervisor_start_ticks"])
            record(key,status="adopted_existing_phase",supervisor_pid=previous["supervisor_pid"],terminal_record=str(active))
        while True:
            if active.exists():
                terminal=json.loads(active.read_text())
                if terminal["status"]!="running":break
            if child is not None and child.poll() is not None:
                raise RuntimeError("Phase supervisor exited without a terminal record")
            if active.exists() and terminal["status"]=="running" and process_ticks(terminal["supervisor_pid"])!=terminal["supervisor_start_ticks"]:
                raise RuntimeError("Phase supervisor lost before committed terminal status; no duplicate model is launched")
            if time.monotonic()-started>timeout+60:
                raise RuntimeError("Phase terminal record deadline exceeded")
            time.sleep(1)
        if child is not None:child.wait(timeout=15)
        record(key,status="complete" if terminal["status"]=="complete" else "failed_resumable",
               exit_code=terminal["exit_code"],seconds=terminal["seconds"],model_pid=terminal["child_pid"],terminal_record=str(active))
        if terminal["status"]!="complete" or terminal["exit_code"]:
            raise RuntimeError(f"{key} exited {terminal['exit_code']}; inspect committed terminal record")
    def worker(device, specs):
        for spec in specs:
            if stop.is_set():
                return
            fold = out / f"fold_{spec['fold']}"
            assert all(sha(fold / f"{k}_studies.parquet")==h for k,h in spec["membership_sha256"].items())
            select = pd.read_parquet(fold / "select_studies.parquet")
            outer = pd.read_parquet(fold / "outer_studies.parquet")
            fit, evaluation = fold / "fit", fold / "outer_evaluation"
            common = ["--cohort",str(Path(a.cohort).resolve()),"--device",device,"--memory-gb","16",
                      "--max-views","12","--crops-per-group","1","--geometry-dim","38",
                      "--input-protocol-manifest",str(out / "input_protocol.json"),"--wandb"]
            if not (fit / "training_complete.json").exists():
                free = int(subprocess.check_output(["nvidia-smi","-i",device.split(":")[-1],"--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())
                if free < 18*1024:
                    raise RuntimeError(f"{device} has insufficient reviewed capacity; no new model process launched")
                command = [sys.executable,str(snapshot / "step3/physiology_strict_resumable.py"),"train",
                           "--checkpoint",m["initial_bundle"],"--out",str(fit),"--split-dir",str(fold),
                           "--train-blocks","1","--epochs","3","--mask-manifest",m["mask_manifest"],
                           "--head-lr",".0001","--stenosis-head-lr",".0001","--pool-lr",".00001","--encoder-lr",".000001",
                           "--accumulation-steps","8","--checkpoint-every-updates","25",*common]
                if (fit / "resume_states/latest.json").exists():
                    command.append("--resume-latest")
                elif fit.exists():
                    raise RuntimeError("Partial fold without a committed resume checkpoint requires inspection; no silent fresh refit")
                phase(f"fold{spec['fold']}_fit",command,fold / "fit.log",6*3600)
            complete = json.loads((fit / "training_complete.json").read_text())
            assert complete["completed_epochs"] == 3 and not complete["test_evaluated"]
            history = pd.read_csv(fit / "history.csv")
            assert set(history.epoch)=={0,1,2} and len(history)==3 and history.val_auroc.notna().any()
            selected_epoch = int(history.sort_values(["val_auroc","epoch"],ascending=[False,True]).iloc[0].epoch)
            import torch
            selected_payload = torch.load(fit / "best.pt",map_location="cpu",weights_only=False,mmap=True)
            assert selected_payload["epoch"] == selected_epoch
            best_sha = sha(fit / "best.pt")
            assert best_sha == complete["selected_checkpoint_sha256"]
            for epoch in range(3):
                verify_predictions(fit,f"epoch_{epoch:02d}_val",select,sha(fit / f"epoch_{epoch:02d}.pt"))
            if not (evaluation / "outer_complete.json").exists():
                command = [sys.executable,str(snapshot / "step3/physiology_strict_resumable.py"),"evaluate",
                           "--checkpoint",str(fit / "best.pt"),"--out",str(evaluation),
                           "--evaluate-studies",str(fold / "outer_studies.parquet"),"--evaluate-prefix","outer",
                           "--train-blocks","0","--bootstrap","1000",*common]
                phase(f"fold{spec['fold']}_outer",command,fold / "outer.log",3600)
            verify_predictions(evaluation,"outer",outer,best_sha)
            if not (evaluation / "outer_dual_endpoint_audit.json").exists():
                phase(f"fold{spec['fold']}_endpoint_audit",
                      [sys.executable,str(snapshot / "step3/physiology_raw_result_audit.py"),"--evaluation",str(evaluation),
                       "--prefix","outer","--cohort",str(Path(a.cohort).resolve()),"--training",str(fit),
                       "--train-study-manifest",str(fold / "train_studies.parquet"),"--wandb"],fold / "endpoint_audit.log",900)
    def guarded_worker(device,specs):
        try:worker(device,specs)
        except Exception as error:
            stop.set()
            with mutex:
                state.setdefault("worker_failures",[]).append(dict(device=device,error_type=type(error).__name__,error=str(error)))
                for child in children.values():
                    if child.poll() is None:
                        try:os.killpg(child.pid,signal.SIGTERM)
                        except ProcessLookupError:pass
                write_json(out/"process.json",state)
            raise
    try:
        write_json(out / "process.json",state)
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            futures = [pool.submit(guarded_worker,device,m["folds"][i::len(devices)]) for i,device in enumerate(devices)]
            for future in futures:
                future.result()
        if stop.is_set():
            raise RuntimeError("Supervisor interrupted")
        pressure, wide = [], []
        for i in range(5):
            evaluation = out / f"fold_{i}/outer_evaluation"
            q = pd.read_parquet(evaluation / "outer_pressure_predictions.parquet")
            q["fold"] = i
            prior = json.loads((evaluation / "outer_dual_endpoint_audit.json").read_text())["training_endpoint_priors"]
            q["modality_prior"] = q.kind.map(prior)
            pressure.append(q)
            wide.append(pd.read_parquet(evaluation / "outer_wide_predictions.parquet"))
        pressure, wide = pd.concat(pressure,ignore_index=True), pd.concat(wide)
        assert pressure.StudyInstanceUID.nunique()==283 and pressure.patient_id_anon.nunique()==266 and len(pressure)==302
        assert wide.index.is_unique and len(wide)==283
        from physiology_finetune_v2 import physiology_metrics,plot_pressure
        pressure.to_parquet(out / "oof_pressure_predictions.parquet",index=False)
        wide.to_parquet(out / "oof_all18_and_dual_pressure.parquet")
        physiology_metrics(pressure,1000).to_csv(out / "oof_metrics.csv",index=False)
        plot_pressure(pressure,out,"oof")
        state.update(status="complete",completed_utc=datetime.now(timezone.utc).isoformat())
        write_json(out / "complete.json",dict(state="complete",fixed_test_evaluated=False,control_only=True,
                   fold_models_ensembled=False,pressure_timing_verified=False,ancestry_audit_complete=False,
                   oof_predictions_sha256=sha(out / "oof_all18_and_dual_pressure.parquet")))
    except Exception as error:
        stop.set()
        state.update(status="interrupted_resumable" if state["status"]=="interrupted_resumable" else "failed_resumable",
                     error_type=type(error).__name__,error=str(error))
        raise
    finally:
        write_json(out / "process.json",state)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("run",))
    p.add_argument("--runtime-manifest",required=True)
    p.add_argument("--prior",default="physiology_strict_raw_cv_v1")
    p.add_argument("--out",default="physiology_strict_cv_resumable_v3")
    p.add_argument("--cohort",default="physiology_canonical_geometry_v1")
    p.add_argument("--devices",default="cuda:0,cuda:1")
    a=p.parse_args();{"prepare":prepare,"run":run}[a.command](a)
