"""Observe exact detached worker and verify completed immutable run artifacts.

The first v2 worker snapshot has a final W&B Summary.update keyword-argument
incompatibility, after committing all model states and prediction manifests.
This separate observer can finish that bookkeeping with the installed API.
It never changes source snapshots, model/data bytes, sampling or predictions,
and never treats an incomplete/failed training run as completed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from experiment_protocol import write_json_atomic
from integrated_data import sha256_file
from integrated_training_state import json_fingerprint
from launch_integrated_resumable import is_same_process
from train_integrated_resumable import selected_distal_score, verify_files

EXPECTED_LOGGING_ERROR = repr(TypeError("Summary.update() got an unexpected keyword argument 'selected_epoch'"))


def verify_completed(out):
    out = Path(out)
    config = json.loads((out/"run_config.json").read_text())
    verify_files(config["file_bindings"])
    source = out/"source"
    if sha256_file(source/"snapshot_manifest.json") != config["source_snapshot_sha256"]:
        raise ValueError("Frozen worker source manifest changed")
    for relative, digest in json.loads((source/"snapshot_manifest.json").read_text())["files"].items():
        if sha256_file(source/relative) != digest:
            raise ValueError("Frozen worker Python implementation changed")
    pointer = json.loads((out/"resume_state.json").read_text())
    if pointer["phase"] != "complete":
        raise ValueError("Training has not committed a complete state")
    state_path = out/pointer["file"]
    if sha256_file(state_path) != pointer["sha256"]:
        raise ValueError("Completed optimizer/RNG state is corrupt")
    payload = torch.load(state_path, map_location="cpu", weights_only=False)
    progress = payload["progress"]
    if payload["bindings"]["configuration_sha256"] != json_fingerprint(config):
        raise ValueError("Completed state configuration differs from its frozen launch")
    epochs, visits = config["training"]["epochs"], config["training"]["steps_per_epoch"]
    if not config["training"].get("smoke", False) and (epochs != 3 or visits != 3000):
        raise ValueError("The real candidate requires exactly3epochs of3000sampled studyvisits")
    if progress["phase"] != "complete" or progress["epoch"] != epochs or len(progress["history"]) != epochs or progress["best_epoch"] is None:
        raise ValueError("Not every declared sampled epoch completed validation and selection")
    if len(progress["timings"]) != epochs*visits:
        raise ValueError("Completed run does not contain the declared sampled study visits")
    plan = json.loads(Path(config["sampling_plan"]).read_text())
    if plan["plan_sha256"] != config["sampling_plan_sha256"]:
        raise ValueError("The completed run's sampled order changed")
    for epoch in range(epochs):
        rows = [r for r in progress["timings"] if r["epoch"] == epoch]
        if ([r["step"] for r in rows] != list(range(visits))
                or [r["uid"] for r in rows] != plan["study_uids_by_epoch"][epoch]
                or any(r["measured_encoder_calls"] > 2 for r in rows)):
            raise ValueError("An epoch differs from its exact3,000-study sampled order or two-pass budget")
    del payload
    manifest = json.loads((out/"manifest.json").read_text())
    if manifest.get("state") != "complete" or manifest.get("completed_sampled_study_visits") != epochs*visits:
        raise ValueError("Selected prediction manifest was not successfully committed")
    frozen = json.loads((Path(config["readability_root"])/"val_bags.json").read_text())
    expected_bags = [r for r in frozen["studies"] if r["FileNames"]]
    if len(expected_bags) != len(frozen["studies"]):
        raise ValueError("Frozen validation bags contain an unhandled all-empty study")
    expected_uids = [r["StudyInstanceUID"] for r in expected_bags]
    scores = []
    for epoch in range(epochs):
        root = out/f"epoch_{epoch:02d}_val"
        saved = json.loads((root/"manifest.json").read_text())
        if saved.get("state") != "complete" or saved["studies"] != expected_bags:
            raise ValueError("An epoch did not evaluate the exact full frozen raw validation cohort")
        if sha256_file(root/"val_predictions.parquet") != saved["runtime"]["predictions_sha256"]:
            raise ValueError("An epoch prediction table changed")
        predictions = pd.read_parquet(root/"val_predictions.parquet")
        if predictions.index.has_duplicates or predictions.index.astype(str).tolist() != expected_uids:
            raise ValueError("An epoch prediction table lacks unique full frozen validation coverage")
        passes = pd.read_csv(root/"val_pass_audit.csv")
        if passes.StudyInstanceUID.astype(str).tolist() != expected_uids or passes.measured_encoder_calls.gt(2).any():
            raise ValueError("Validation runtime study order or measured two-pass budget differs")
        if sha256_file(out/f"epoch_{epoch:02d}.pt") != saved["checkpoint_sha256"]:
            raise ValueError("An epoch checkpoint changed")
        scores.append(selected_distal_score(pd.read_csv(root/"val_metrics.csv")))
    if not np.isfinite(scores).any() or progress["best_epoch"] != int(np.nanargmax(scores)):
        raise ValueError("Selected checkpoint does not maximize the predeclared four-distal raw validation criterion")
    if not np.isclose(progress["best_score"], scores[progress["best_epoch"]], rtol=0, atol=1e-12):
        raise ValueError("Selected validation score differs from its saved segment metrics")
    if manifest["studies"] != expected_bags or sha256_file(out/"val_predictions.parquet") != manifest["runtime"]["predictions_sha256"]:
        raise ValueError("Selected raw prediction bags or bytes changed")
    if sha256_file(out/"best.pt") != manifest["checkpoint_sha256"]:
        raise ValueError("Selected full model bundle changed")
    failure_path = out/"failure.json"
    failure = json.loads(failure_path.read_text()) if failure_path.exists() else None
    if failure and failure.get("error") != EXPECTED_LOGGING_ERROR:
        raise ValueError("Terminal worker failure is not the known post-training W&B bookkeeping incompatibility")
    if failure and failure.get("committed_resume_pointer") != pointer:
        raise ValueError("Known logging failure was not recorded after the complete committed training state")
    return config, progress, manifest, failure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()
    out = Path(args.out).resolve()
    process = json.loads((out/"process.json").read_text())
    while is_same_process(process):
        if not args.watch:
            raise RuntimeError("Exact training worker is still alive; do not finalize or touch its W&B run")
        write_json_atomic(out/"finalization_observer_state.json", {"state": "waiting", "worker_pid": process["pid"], "worker_start_ticks": process["start_ticks"]})
        time.sleep(30)
    try:
        config, progress, manifest, failure = verify_completed(out)
        if args.wandb:
            import wandb
            run = wandb.init(project="deepcoro-segmentation", entity="mhi_ai", id=config["wandb_run_id"], resume="must", dir=str(out))
            run.summary.update({"selected_epoch": progress["best_epoch"], "selected_distal_mean_r": progress["best_score"],
                                "target_gates_claimed": False, "completed_sampled_study_visits": manifest["completed_sampled_study_visits"],
                                "final_artifact_hash_verification_passed": True,
                                "post_training_logging_repaired": bool(failure),
                                "original_worker_nonzero_logging_failure": bool(failure),
                                "original_worker_error_preserved": failure["error"] if failure else "none",
                                "original_worker_exit_status_observation": "not reaped by this observer; original terminal error/log is preserved"})
            run.finish(exit_code=0)
        write_json_atomic(out/"finalization_observer_state.json", {"state": "reporting_complete", "selected_epoch": progress["best_epoch"],
                          "selected_distal_mean_r": progress["best_score"], "post_training_logging_repaired": bool(failure),
                          "original_failure_evidence_preserved": bool(failure), "predictions_or_model_bytes_changed": False,
                          "original_worker_terminal_error": failure["error"] if failure else None,
                          "original_worker_exit_code_observed": False, "original_worker_exit_status_rewritten": False,
                          "target_gates_claimed": False})
    except Exception as exc:
        write_json_atomic(out/"finalization_observer_state.json", {"state": "requires_recovery_or_review", "error": repr(exc),
                          "worker_pid": process["pid"], "worker_start_ticks": process["start_ticks"], "target_gates_claimed": False})
        raise


if __name__ == "__main__":
    main()
