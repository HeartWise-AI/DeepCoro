"""CPU-only completed-CV source attestation, including explicit recovery code."""
from __future__ import annotations

import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,data):
    tmp=Path(str(path)+".tmp");tmp.write_text(json.dumps(data,indent=2)+"\n");tmp.replace(path)


def command_scope(command,runtime_path,runtime):
    original=Path(runtime["model_entrypoint"]).resolve();entry=Path(command[1]).resolve()
    if entry==original:
        if command[2] not in ("train","evaluate"):raise ValueError("Unknown original phase")
        return "original_frozen_source"
    if entry==Path(runtime["guarded_entrypoint"]).resolve():
        if (command[2:4]!=["--entrypoint",str(original)] or command[4]!="--runtime-manifest"
            or Path(command[5]).resolve()!=runtime_path.resolve() or command[6] not in ("train","evaluate")):
            raise ValueError("Guarded phase contradicts explicit frozen runtime")
        return "original_frozen_source_with_explicit_discarded_constructor_guard"
    raise ValueError("Unexpected model execution entrypoint")


def source_check(cv,runtime_path):
    runtime=json.loads(runtime_path.read_text())
    if sha(cv/"manifest.json")!=runtime["unchanged_cv_manifest_sha256"]:raise ValueError("CV definition changed")
    for path,digest in runtime["file_guards"].items():
        if sha(path)!=digest:raise ValueError("Operational source/proof changed")
    if sha(cv/"execution_source_hashes.json")!=runtime["unchanged_learning_data_recipe_source_manifest_sha256"]:
        raise ValueError("Learning source manifest changed")
    snapshot=json.loads((cv/"manifest.json").read_text())["execution_snapshot"]
    for relative,digest in json.loads((cv/"execution_source_hashes.json").read_text()).items():
        if sha(Path(snapshot)/relative)!=digest:raise ValueError("Learning source bytes changed")
    return runtime


def attest(cv,runtime_path):
    import pandas as pd
    runtime=source_check(cv,runtime_path);definition=json.loads((cv/"manifest.json").read_text());folds=[]
    all_cases=[]
    for f in definition["folds"]:
        fold=cv/f"fold_{f['fold']}";cases=pd.read_parquet(fold/"outer_studies.parquet");train=pd.read_parquet(fold/"train_studies.parquet")
        assert not set(cases.patient_id_anon).intersection(train.patient_id_anon)
        all_cases.append(cases);phases=[]
        for phase in ("fit","outer"):
            records=sorted((cv/f"phase_records/fold{f['fold']}_{phase}").glob("attempt_*_terminal.json"))
            assert records
            for path in records:
                record=json.loads(path.read_text());assert record["status"]!="running"
                phases.append(dict(phase=phase,receipt=str(path),receipt_sha256=sha(path),scope=command_scope(record["command"],runtime_path,runtime),
                                   native_exit_code=record["exit_code"],timed_out=record["timed_out"],signal=record["signal"],seconds=record["seconds"]))
            last=json.loads(records[-1].read_text());assert last["status"]=="complete" and last["exit_code"]==0 and not last["timed_out"] and last["signal"] is None
        manifest=fold/"outer_evaluation/outer_manifest.json";meta=json.loads(manifest.read_text())
        assert meta["state"]=="complete" and meta["runtime"]["max_measured_encoder_passes"]<=2
        assert {r["StudyInstanceUID"]:r["FileNames"] for r in meta["studies"]}=={r.uid:list(r.files) for r in cases.itertuples()}
        assert sha(fold/"fit/best.pt")==meta["checkpoint_sha256"]
        pred=Path(meta["runtime"]["prediction_path"]);assert sha(pred)==meta["runtime"]["predictions_sha256"]
        wide=pd.read_parquet(pred);assert wide.index.is_unique and set(wide.index)==set(cases.uid) and wide.shape[1]==40
        folds.append(dict(fold=f["fold"],outer_studies=len(cases),outer_patients=cases.patient_id_anon.nunique(),
                          canonical_training_outer_patient_overlap=0,selected_checkpoint_sha256=meta["checkpoint_sha256"],
                          predictions_sha256=sha(pred),actual_ordered_input_bags_checked=True,all40_outputs_preserved=True,
                          maximum_actual_encoder_calls=meta["runtime"]["max_measured_encoder_passes"],phases=phases))
    cases=pd.concat(all_cases);assert len(cases)==283 and cases.uid.nunique()==283 and cases.patient_id_anon.nunique()==266
    complete=json.loads((cv/"complete.json").read_text());assert complete["state"]=="complete" and not complete["fixed_test_evaluated"]
    return dict(state="complete",created_utc=datetime.now(timezone.utc).isoformat(),scope="Execution/source provenance attestation; no model, selection, data or outcome changes",
                learning_data_recipe_source_sha256=runtime["unchanged_learning_data_recipe_source_manifest_sha256"],
                additional_operational_runtime_sha256=sha(runtime_path),additional_operational_runtime=str(runtime_path),
                attestation_source_sha256=sha(__file__),original_initialization_math_overwritten_by_full_state=True,
                actual_guard_train_parity_proof_sha256=sha(runtime["gpu_parity"]),actual_guard_cpu_state_and_rng_proof_sha256=sha(runtime["cpu_checks"]),
                outer_studies=283,outer_patients=266,folds=folds,one_selected_model_per_outer_fold=True,
                one_common_model_across_all_outer_patients=False,inference_ensemble=False,fixed_test_evaluated=False,
                future_replayed_training_bitwise_claimed=False,pressure_timing_verified=False,wire_position_verified=False,
                ancestry_audit_complete=False,unresolved_ssl_videos=24,combined_goal_certified=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("cv","runtime","out"):p.add_argument("--"+name,required=True)
    a=p.parse_args();cv=Path(a.cv).resolve();runtime_path=Path(a.runtime).resolve();out=Path(a.out).resolve();out.mkdir(exist_ok=True)
    import fcntl
    lock=(out/"observer.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    runtime=source_check(cv,runtime_path);expected=sha(runtime_path)
    while True:
        assert sha(runtime_path)==expected
        status=json.loads((cv/"process.json").read_text())["status"]
        summary_state=json.loads((cv/"summary_watch.json").read_text()).get("status") if (cv/"summary_watch.json").exists() else None
        if status=="complete" and summary_state=="complete" and (cv/"summary_wandb_url.txt").exists():break
        write(out/"state.json",dict(state="waiting_complete_cv_and_summary" if status=="running" else "waiting_inspected_cv_recovery",
                                    cv_status=status,runtime_sha256=expected,gpu_used=False))
        time.sleep(30)
    report=attest(cv,runtime_path);write(out/"attestation.json",report)
    import wandb
    url=(cv/"summary_wandb_url.txt").read_text().strip();run=wandb.init(entity="mhi_ai",project="deepcoro-segmentation",id=url.rsplit("/",1)[-1],resume="must",dir=str(out))
    artifact=wandb.Artifact("strict-cv-actual-execution-source-attestation-v1",type="execution-provenance",metadata=dict(runtime_sha256=expected,combined_goal_certified=False))
    artifact.add_file(str(out/"attestation.json"));artifact.add_file(str(runtime_path));artifact.add_file(__file__);run.log_artifact(artifact)
    run.summary.update(dict(additional_constructor_runtime_sha256=expected,actual_execution_attestation_sha256=sha(out/"attestation.json"),future_training_bitwise_claimed=False));run.finish()
    write(out/"state.json",dict(state="complete",gpu_used=False,attestation_sha256=sha(out/"attestation.json"),wandb_url=url))
    print(json.dumps({k:v for k,v in report.items() if k!="folds"}),flush=True)


if __name__=="__main__":main()
