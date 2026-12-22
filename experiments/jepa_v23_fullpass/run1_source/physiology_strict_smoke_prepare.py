"""Freeze representative strict-control train/inner-val bags; no GPU launch."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from physiology_raw_protocol_v2 import make_execution_snapshot, sha, write_json


def select_shapes(frame, labels, targets, desired_kinds):
    known = labels.groupby("StudyInstanceUID").kind.agg(set)
    candidates = frame.copy()
    candidates["view_count"] = candidates.files.map(len)
    candidates["uid_hash"] = candidates.uid.map(lambda u: hashlib.sha256(u.encode()).hexdigest())
    selected, used = [], set()
    for target, kind in zip(targets, desired_kinds):
        q = candidates[~candidates.patient_id_anon.isin(used)
                       & candidates.uid.map(lambda u: kind in known.get(u, set()))].copy()
        q["shape_distance"] = (q.view_count-target).abs()
        row = q.sort_values(["shape_distance", "uid_hash"]).iloc[0]
        used.add(row.patient_id_anon)
        selected.append(row)
    return pd.DataFrame(selected).drop(columns=["view_count", "uid_hash", "shape_distance"], errors="ignore").reset_index(drop=True)


def main():
    out = Path("physiology_strict_smoke_v1").resolve()
    out.mkdir()
    fold = Path("physiology_strict_raw_cv_v1/fold_0")
    parent = json.loads(Path("physiology_strict_raw_cv_v1/manifest.json").read_text())
    membership = json.loads((fold / "membership.json").read_text())
    assert all(sha(fold / f"{k}_studies.parquet") == h for k, h in membership["membership_sha256"].items())
    labels = pd.read_parquet("physiology_canonical_geometry_v1/strict_labels.parquet")
    train = select_shapes(pd.read_parquet(fold / "train_studies.parquet"), labels,
                          [4, 6, 8, 12, 4, 6, 8, 12], ["FFR", "iFR", "FFR", "iFR", "iFR", "FFR", "iFR", "FFR"])
    select = select_shapes(pd.read_parquet(fold / "select_studies.parquet"), labels,
                           [4, 6, 8, 12], ["FFR", "iFR", "FFR", "iFR"])
    assert not set(train.patient_id_anon) & set(select.patient_id_anon)
    assert train.files.map(len).max() == 12
    inputs = out / "inputs"
    inputs.mkdir()
    train.to_parquet(inputs / "train_studies.parquet", index=False)
    select.to_parquet(inputs / "select_studies.parquet", index=False)
    protocol = dict(state="complete", protocol="strict_shape_and_gradient_engineering_smoke",
                    canonical_identity_manifest_sha256=parent["canonical_identity_manifest_sha256"],
                    parent_memberships_sha256=sha(Path("physiology_strict_raw_cv_v1/manifest.json")),
                    source_role="fold0 train and inner-selection only; no outer-fold or reserved test studies",
                    max_views=12, input_selection_uses_pressure_values_or_outcomes=False,
                    endpoint_availability_used_for_gradient_coverage=True,
                    video_selection="exact frozen shared readable raw bags; filenames sorted, cap12; no runtime refill",
                    train_shapes=train.files.map(len).tolist(), inner_val_shapes=select.files.map(len).tolist(),
                    train_studies=len(train), train_patients=train.patient_id_anon.nunique(),
                    inner_val_studies=len(select), inner_val_patients=select.patient_id_anon.nunique(),
                    train_rows_sha256=sha(inputs / "train_studies.parquet"),
                    inner_val_rows_sha256=sha(inputs / "select_studies.parquet"),
                    initial_bundle_sha256=parent["initial_bundle_sha256"], mask_manifest_sha256=parent["mask_manifest_sha256"],
                    geometry_normalization="four training studies only; engineering timing not an accuracy experiment",
                    deployment_encoder_call_limit=2, training_mask_aux_encoder_calls_separate=True,
                    pressure_timing_verified=False, ancestry_audit_complete=False, unresolved_ssl_videos=24)
    write_json(out / "input_protocol.json", protocol)
    snapshot, hashes = make_execution_snapshot(out)
    command = [sys.executable, str(snapshot / "step3/physiology_strict_finetune.py"), "smoke",
               "--checkpoint", parent["initial_bundle"], "--out", str(out / "fit"),
               "--cohort", str(Path("physiology_canonical_geometry_v1").resolve()), "--split-dir", str(inputs),
               "--input-protocol-manifest", str(out / "input_protocol.json"),
               "--device", "cuda:0", "--memory-gb", "16", "--max-views", "12", "--crops-per-group", "1",
               "--train-blocks", "1", "--geometry-dim", "38", "--steps-per-epoch", "8",
               "--geometry-calibration-studies", "4", "--accumulation-steps", "4", "--ccc-max-batch-views", "12",
               "--stenosis-head-lr", ".0001", "--head-lr", ".0001", "--pool-lr", ".00001", "--encoder-lr", ".000001",
               "--mask-manifest", parent["mask_manifest"], "--mask-weight", ".2", "--mask-every", "4",
               "--workers", "2", "--threads", "4", "--gradient-audit", "--ordered-smoke", "--wandb"]
    plan = dict(state="prepared_not_launched", command=command, input_protocol=protocol,
                snapshot=str(snapshot), source_hashes_sha256=sha(out / "execution_source_hashes.json"),
                python_sources=len(hashes), optimizer_updates=2, training_study_forwards=8,
                geometry_calibration_forwards=4, inner_val_study_forwards=4, total_study_forwards=16,
                extra_training_mask_aux_forwards=2, estimated_peak_gib=12.5, memory_cap_gib=16,
                expected_gpu_job_minutes=2, proposed_maximum_wall_budget_minutes=5,
                accumulation_note="Smoke uses4 rather than final8 to test two optimizer updates, so pressure can reach trunk after zero-initialized output weights update. No accuracy comparison.",
                long_cv_launched=False, model_accuracy_claimed=False)
    write_json(out / "launch_plan.json", plan)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
