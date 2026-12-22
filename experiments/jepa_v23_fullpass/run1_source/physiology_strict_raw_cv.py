"""Prepare/run strict original-val outer CV from a clean fixed-SSL bundle.

Preparation preserves previously frozen patient memberships and never launches
GPU training. The explicit run command is a sequential launcher; each fold starts
from the same fresh initial bundle, selects on inner-val only, and emits pressure
and all18 predictions for its outer fold. Reserved fixed test is never evaluated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pandas as pd

from physiology_raw_protocol_v2 import COHORT_SHA, make_execution_snapshot, sha, write_json


def prepare(a):
    from integrated_inputs import with_frozen_input_bags
    out = Path(a.out).resolve()
    if (out / "manifest.json").exists():
        raise FileExistsError("Strict raw memberships already frozen; choose a new version")
    out.mkdir(parents=True, exist_ok=True)
    prior, cohort, preparation = Path(a.prior_memberships).resolve(), Path(a.cohort).resolve(), Path(a.preparation).resolve()
    policy = json.loads((prior / "strict_membership_manifest.json").read_text())
    initialized = json.loads((preparation / "result.json").read_text())
    assert initialized["state"] == "complete" and sha(initialized["bundle"]) == initialized["bundle_sha256"]
    assert policy["canonical_manifest_sha256"] == COHORT_SHA
    labels = pd.read_parquet(cohort / "strict_labels.parquet")
    assert sha(cohort / "strict_labels.parquet") == policy["pressure_labels_sha256"]
    # Source rows retain all18 targets and canonical hashes. Actual input files
    # are replaced exclusively by common frozen raw bags below.
    reference = pd.read_parquet(cohort / "raw_study_rows.parquet")
    assert reference.uid.is_unique
    shared = Path(a.raw_trainval).resolve()
    shared_meta = json.loads((shared / "manifest.json").read_text())
    assert shared_meta["state"] == "frozen" and shared_meta["unresolved_videos"] == 0
    assert shared_meta["canonical_cohort_sha256"] == COHORT_SHA
    pool = []
    input_audits = {}
    for split in ("train", "val"):
        rows = reference[reference.Split.eq(split)].reset_index(drop=True)
        rows, audit = with_frozen_input_bags(rows, shared / f"{split}_bags.json", 12, COHORT_SHA)
        input_audits[split] = audit
        pool.append(rows)
    source = pd.concat(pool, ignore_index=True).set_index("uid", drop=False)
    protected_test = set(labels.loc[labels.Split.eq("test"), "patient_id_anon"])
    fold_records = []
    for spec in policy["folds"]:
        fold = spec["fold"]
        folder = out / f"fold_{fold}"
        folder.mkdir(exist_ok=True)
        subsets = {}
        for original, name in (("train", "train"), ("inner_select", "select"), ("outer_evaluate", "outer")):
            path = prior / f"fold_{fold}" / f"{original}_study_ids.parquet"
            assert sha(path) == spec["member_file_sha256"][original]
            membership = pd.read_parquet(path)
            rows = source.loc[membership.StudyInstanceUID].reset_index(drop=True)
            assert rows.patient_id_anon.tolist() == membership.patient_id_anon.tolist()
            assert not set(rows.patient_id_anon) & protected_test
            rows.to_parquet(folder / f"{name}_studies.parquet", index=False)
            subsets[name] = rows
        assert not set(subsets["train"].patient_id_anon) & set(subsets["select"].patient_id_anon)
        assert not (set(subsets["train"].patient_id_anon) | set(subsets["select"].patient_id_anon)) & set(subsets["outer"].patient_id_anon)
        assert subsets["outer"].Split.eq("val").all()
        # Scale the old measured full-data estimate by views as a transparent
        # conservative bound; changed masks/crop counts still need a timing smoke.
        old_rows = reference.set_index("uid").loc[subsets["train"].uid]
        old_views = sum(min(12, len(x)) for x in old_rows.files)
        new_views = int(subsets["train"].files.map(len).sum())
        view_ratio = new_views / old_views
        record = dict(fold=fold, **{f"{k}_studies": len(v) for k, v in subsets.items()},
                      **{f"{k}_patients": v.patient_id_anon.nunique() for k, v in subsets.items()},
                      **{f"{k}_videos": int(v.files.map(len).sum()) for k, v in subsets.items()},
                      membership_sha256={k: sha(folder / f"{k}_studies.parquet") for k in subsets},
                      old_curated_train_views=old_views, raw_to_curated_train_view_ratio=view_ratio,
                      conservative_pressure_stage_gpu_hours=spec["estimated_pressure_stage_seconds"] * max(1, view_ratio) / 3600)
        fold_records.append(record)
        write_json(folder / "membership.json", record)
    execution, hashes = make_execution_snapshot(out)
    protocol = dict(state="complete", protocol="strict_fixed_ssl_original_val_outer_cv_raw_readable_cap12",
                    canonical_identity_manifest_sha256=COHORT_SHA, max_views=12,
                    input_audits=input_audits, raw_trainval_manifest_sha256=sha(shared / "manifest.json"),
                    no_predicted_input_gates=True, fixed_test_evaluated=False, ancestry_audit_complete=False,
                    unresolved_ssl_videos=24, endpoint_modality_required_for_inference=False)
    write_json(out / "input_protocol.json", protocol)
    result = dict(state="prepared_no_training_launched", control_only=True, pressure_cv_launched=False,
                  source_membership_manifest_sha256=sha(prior / "strict_membership_manifest.json"),
                  canonical_identity_manifest_sha256=COHORT_SHA, labels_sha256=sha(cohort / "strict_labels.parquet"),
                  initial_bundle=initialized["bundle"], initial_bundle_sha256=initialized["bundle_sha256"],
                  mask_manifest=str(preparation / "arcade_fresh_cache/manifest.json"),
                  mask_manifest_sha256=sha(preparation / "arcade_fresh_cache/manifest.json"),
                  fresh_stenosis_head_lr=1e-4, pressure_head_lr=1e-4, pooling_lr=1e-5, encoder_lr=1e-6,
                  epochs_per_fold=3, train_blocks=1, max_views=12, crops_per_group=1,
                  stenosis_loss=".2*(MAE+.1*per-segment CCC+.3*BCE)", mask_retention_weight=.2,
                  selection="inner raw-validation pooled pressure AUROC; earliest epoch tie-break",
                  outer_cohort="283 original-val studies/266 canonical patients, excluding documented ancestral exposure",
                  original_train_studies_retained_every_fold=1374, fixed_test_used=False,
                  strict_base_supervised_task_weights_reused=False, external_teacher_masks_used=False,
                  execution_snapshot=str(execution), execution_source_hashes_sha256=sha(out / "execution_source_hashes.json"),
                  prior_full_data_pressure_estimate_gpu_hours=policy["pressure_stage_serial_gpu_hours"],
                  conservative_raw_pressure_estimate_gpu_hours=sum(r["conservative_pressure_stage_gpu_hours"] for r in fold_records),
                  timing_limitation="View-ratio bound uses old full-view smoke; fresh mask crop counts and joint fresh-head gradients require measured smoke before scheduling",
                  pressure_timing_verified=False, wire_position_verified=False, unresolved_ssl_videos=24,
                  arcade_patient_level_identity_available=False, folds=fold_records)
    write_json(out / "manifest.json", result)
    print(json.dumps(result, indent=2), flush=True)


def run(a):
    out = Path(a.out).resolve()
    m = json.loads((out / "manifest.json").read_text())
    assert sha(m["initial_bundle"]) == m["initial_bundle_sha256"]
    assert sha(m["mask_manifest"]) == m["mask_manifest_sha256"]
    assert sha(Path(a.cohort) / "strict_labels.parquet") == m["labels_sha256"]
    snapshot = Path(m["execution_snapshot"])
    assert sha(out / "execution_source_hashes.json") == m["execution_source_hashes_sha256"]
    assert all(sha(snapshot / p) == h for p, h in json.loads((out / "execution_source_hashes.json").read_text()).items())
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(snapshot / "step3"), str(snapshot / "echojepa")])
    for spec in m["folds"]:
        if spec["fold"] not in set(map(int, a.folds.split(","))):
            continue
        folder = out / f"fold_{spec['fold']}"
        assert all(sha(folder / f"{k}_studies.parquet") == h for k, h in spec["membership_sha256"].items())
        training, outer = folder / "fit", folder / "outer_evaluation"
        common = ["--cohort", str(Path(a.cohort).resolve()), "--device", a.device, "--memory-gb", str(a.memory_gb),
                  "--max-views", "12", "--crops-per-group", "1", "--geometry-dim", "38",
                  "--input-protocol-manifest", str(out / "input_protocol.json"), "--wandb"]
        if not (training / "training_complete.json").exists():
            if training.exists():
                raise RuntimeError("Incomplete strict fold requires explicit checkpoint/RNG resume; preserve existing artifacts")
            command = [sys.executable, str(snapshot / "step3/physiology_strict_finetune.py"), "train",
                       "--checkpoint", m["initial_bundle"], "--out", str(training), "--split-dir", str(folder),
                       "--train-blocks", "1", "--epochs", "3", "--memory-gb", str(a.memory_gb),
                       "--mask-manifest", m["mask_manifest"], "--head-lr", ".0001", "--stenosis-head-lr", ".0001",
                       "--pool-lr", ".00001", "--encoder-lr", ".000001", "--accumulation-steps", "8", *common]
            with open(folder / "fit.log", "w") as stream:
                subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)
        if not (outer / "outer_complete.json").exists():
            command = [sys.executable, str(snapshot / "step3/physiology_strict_finetune.py"), "evaluate",
                       "--checkpoint", str(training / "best.pt"), "--out", str(outer),
                       "--evaluate-studies", str(folder / "outer_studies.parquet"), "--evaluate-prefix", "outer",
                       "--train-blocks", "0", "--bootstrap", "1000", *common]
            with open(folder / "outer.log", "w") as stream:
                subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)
    # Aggregation is explicitly distinct from selecting/ensembling fold models.
    complete = [out / f"fold_{i}/outer_evaluation/outer_pressure_predictions.parquet" for i in range(5)]
    if all(p.exists() for p in complete):
        pred = pd.concat([pd.read_parquet(p) for p in complete], ignore_index=True)
        assert pred.StudyInstanceUID.nunique() == 283 and pred.patient_id_anon.nunique() == 266
        from physiology_finetune_v2 import physiology_metrics, plot_pressure
        pred.to_parquet(out / "strict_outer_oof_pressure_predictions.parquet", index=False)
        physiology_metrics(pred, bootstrap=1000).to_csv(out / "strict_outer_oof_metrics.csv", index=False)
        plot_pressure(pred, out, "strict_outer_oof")
        write_json(out / "complete.json", dict(state="complete", fold_models_ensembled=False,
                   fixed_test_evaluated=False, pressure_timing_verified=False, ancestry_audit_complete=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "run"))
    p.add_argument("--out", default="physiology_strict_raw_cv_v1")
    p.add_argument("--cohort", default="physiology_canonical_geometry_v1")
    p.add_argument("--prior-memberships", default="physiology_strict_cv_plan_v1")
    p.add_argument("--preparation", default="physiology_strict_ssl_ep60_prepare_v2")
    p.add_argument("--raw-trainval", default="../cohorts/raw_trainval_readable_cap12_v3")
    p.add_argument("--device", default="cuda:2")
    p.add_argument("--memory-gb", type=float, default=16)
    p.add_argument("--folds", default="0,1,2,3,4")
    args = p.parse_args()
    {"prepare": prepare, "run": run}[args.command](args)
