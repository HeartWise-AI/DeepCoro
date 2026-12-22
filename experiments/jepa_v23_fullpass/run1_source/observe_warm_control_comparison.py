"""Compare a preselected warm control only after its supervised inference ends.

The observer cannot launch/restart inference or choose a checkpoint. Complete
union coverage is required before the predeclared baseline cohort is scored.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd

from experiment_protocol import file_sha256, write_json_atomic


def identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return {"start_ticks": fields[19], "state": fields[0]}
    except FileNotFoundError:
        return None


def same_live_process(pid, start_ticks):
    actual = identity(pid)
    return bool(actual and actual["start_ticks"] == str(start_ticks) and actual["state"] != "Z")


def verify_guards(config):
    for path, expected in config["file_guards"].items():
        if file_sha256(path) != expected:
            raise ValueError(f"Frozen comparison dependency changed: {Path(path).name}")


def verify_terminal(config, receipt):
    expected = config["producer"]
    for key in ("child_pid", "child_start_ticks", "supervisor_pid", "supervisor_start_ticks", "command"):
        if receipt.get(key) != expected[key]:
            raise ValueError("Terminal receipt belongs to a different inference process")
    if (receipt.get("status") != "complete" or receipt.get("exit_code") != 0
            or receipt.get("timed_out") is not False or receipt.get("signal") is not None):
        raise ValueError("Exact inference child has no successful observed terminal receipt")


def verify_predictions(config):
    root = Path(config["inference_directory"])
    manifest = json.loads((root / "manifest.json").read_text())
    protocol = json.loads(Path(config["protocol_path"]).read_text())
    selection = json.loads(Path(config["selection_lock_path"]).read_text())
    if (manifest.get("state") != "complete" or manifest.get("split") != "test"
            or manifest.get("engineering_smoke_only") is not False
            or manifest.get("protocol_sha256") != protocol["protocol_sha256"]
            or manifest.get("model_source_sha256") != protocol["source_sha256"]
            or manifest.get("selection_lock_sha256") != selection["selection_lock_sha256"]
            or manifest.get("checkpoint_sha256") != selection["selected"]["checkpoint_sha256"]
            or manifest.get("raw_bags_sha256") != protocol["raw_bags_sha256"]
            or manifest.get("no_final_candidate_selection_from_test") is not True):
        raise ValueError("Completed control does not match its frozen model/source/input/selection")
    cases = json.loads(Path(protocol["raw_bags"]).read_text())["studies"]
    expected = [str(row["StudyInstanceUID"]) for row in cases]
    actual_cases = [{k: row[k] for k in ("StudyInstanceUID", "FileNames")} for row in manifest["studies"]]
    required_cases = [{k: row[k] for k in ("StudyInstanceUID", "FileNames")} for row in cases]
    if (len(expected) != config["required_union_studies"] or len(set(expected)) != len(expected)
            or actual_cases != required_cases):
        raise ValueError("Inference lacks the exact ordered complete union of frozen bags")
    prediction = root / "test_predictions.parquet"
    if file_sha256(prediction) != manifest.get("runtime", {}).get("predictions_sha256"):
        raise ValueError("Committed prediction bytes changed")
    frame = pd.read_parquet(prediction)
    if (frame.index.astype(str).tolist() != expected or frame.index.has_duplicates
            or set(frame.columns) != set(protocol["required_outputs"])
            or not np.isfinite(frame.to_numpy(dtype=float)).all()):
        raise ValueError("Every union study must retain all finite stenosis and pressure outputs")
    audit_path = root / "pass_audit.csv"
    audit = pd.read_csv(audit_path, dtype={"StudyInstanceUID": str})
    if (audit.StudyInstanceUID.tolist() != expected
            or not audit.measured_encoder_calls.isin([1, 2]).all()
            or not audit.measured_encoder_calls.eq(audit.encoder_passes).all()):
        raise ValueError("Actual per-study encoder call audit is incomplete or exceeds two")
    for case, row in zip(cases, audit.itertuples(), strict=True):
        provenance = json.loads(row.video_provenance)
        if ([v["FileName"] for v in provenance] != case["FileNames"]
                or len(provenance) != int(row.full_views)):
            raise ValueError("Actual decoded input provenance differs from the frozen bag")
    return {"studies": len(frame), "outputs_per_study": len(frame.columns),
            "prediction_sha256": file_sha256(prediction),
            "manifest_sha256": file_sha256(root / "manifest.json"),
            "pass_audit_sha256": file_sha256(audit_path),
            "maximum_encoder_calls": int(audit.measured_encoder_calls.max()),
            "full_union_verified_before_frozen_baseline_subset": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    root = args.config.resolve().parent
    config = json.loads(args.config.read_text())
    config_sha = file_sha256(args.config)
    with (root / "observer.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = root / "state.json"
        if state_path.exists() or (Path(config["comparison_output"]) / "summary.json").exists():
            raise FileExistsError("Observer already started; inspect its exact prior state before any recovery")
        observer = {"pid": os.getpid(), **identity(os.getpid())}

        def save(status, **extra):
            write_json_atomic(state_path, {"status": status, "config_sha256": config_sha,
                "observer": observer, "updated_unix": time.time(), **extra})

        try:
            verify_guards(config)
            producer = config["producer"]
            while True:
                receipt = json.loads(Path(config["terminal_receipt"]).read_text())
                for key in ("child_pid", "child_start_ticks", "supervisor_pid", "supervisor_start_ticks", "command"):
                    if receipt.get(key) != producer[key]:
                        raise ValueError("Observed inference identity changed")
                if receipt.get("status") != "running":
                    verify_terminal(config, receipt)
                    break
                if not same_live_process(producer["supervisor_pid"], producer["supervisor_start_ticks"]):
                    raise RuntimeError("Inference supervisor is absent without a terminal receipt; no inferred exit code")
                save("waiting_for_exact_inference_terminal")
                time.sleep(30)
            if same_live_process(producer["child_pid"], producer["child_start_ticks"]):
                raise RuntimeError("Success receipt conflicts with a live original inference child")
            verify_guards(config)
            evidence = verify_predictions(config)
            save("evaluating_fixed_baseline_cohort", inference=evidence,
                 terminal_sha256=file_sha256(config["terminal_receipt"]))
            with (root / "comparison.log").open("x") as log:
                process = subprocess.Popen(config["comparison_command"], cwd=config["cwd"],
                    stdout=log, stderr=subprocess.STDOUT)
                save("evaluating_fixed_baseline_cohort", inference=evidence,
                     comparison_pid=process.pid, comparison_start_ticks=identity(process.pid)["start_ticks"])
                code = process.wait()
            if code:
                raise RuntimeError(f"Frozen CPU comparison exited {code}; preserve partial artifacts")
            summary = Path(config["comparison_output"]) / "summary.json"
            result = json.loads(summary.read_text())
            if (result["paired_macro"]["studies"] != config["required_canonical_studies"]
                    or not result["input_protocol_audit"]["same_raw_video_bags_verified"]):
                raise ValueError("Comparison did not retain the exact canonical matched-input cohort")
            save("complete", inference=evidence, comparison_exit_code=code,
                 summary_sha256=file_sha256(summary), full_objective_met=False,
                 no_test_based_selection=True)
        except BaseException as exc:
            save("needs_inspection", error=repr(exc))
            raise


if __name__ == "__main__":
    main()
