"""Prepare the frozen-cohort all-18 joint stenosis candidate, without training.

This command performs CPU cohort/label/file-list checks and writes the exact
run configuration for review. It never launches a GPU worker or evaluates test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex

import numpy as np
import pandas as pd

from experiment_protocol import assert_patient_disjoint, load_canonical_cohort, write_json_atomic
from integrated_data import sha256_file
from integrated_model import ALL_SEGMENTS
from integrated_study import study_rows
from integrated_inputs import with_authoritative_diagnostic_inputs
from integrated_inputs import authoritative_diagnostic_videos

FROZEN_SHA = "dae79cfa55bccc143f2cd136fec894ba02ad6793c3f15a46cf43d4823b16e648"


def cohort_summary(rows):
    counts = rows.files.map(len)
    return {"studies": len(rows), "canonical_patients": rows.patient_id_anon.nunique(),
            "diagnostic_videos": int(counts.sum()),
            "videos_per_study_median": float(counts.median()),
            "videos_per_study_p90": float(counts.quantile(.90)),
            "studies_with_more_than12_views": int((counts > 12).sum()),
            "cohort_audit": rows.attrs.get("cohort_audit"),
            "missing_segment_labels": {g:int(rows[f"{g}_stenosis"].isna().sum()) for g in ALL_SEGMENTS}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort-manifest", default="../cohorts/canonical_v1.parquet")
    p.add_argument("--cohort-sha256", default=FROZEN_SHA)
    p.add_argument("--checkpoint", default="integrated_bundle_mixed_v1/model.pt")
    p.add_argument("--train-videos", nargs="+", default=["train_extra_videos.parquet", "../step2/pilot_videos.parquet", "phys_trainval_videos.parquet", "train_y_videos.parquet"])
    p.add_argument("--train-population", choices=("provided", "all_canonical_raw"), default="provided")
    p.add_argument("--val-videos", nargs="+", default=["val_videos.parquet"])
    p.add_argument("--mask-manifest", default="integrated_mixed_cache_v1/manifest.json")
    p.add_argument("--out", default="integrated_joint_canonical_v1")
    p.add_argument("--device", default="cuda:3", help="Requested device in the prepared command; allocation is still required before launch")
    p.add_argument("--train-blocks", type=int, default=1)
    p.add_argument("--decoder-variant", choices=("v1", "multilayer_v2"), default="multilayer_v2")
    p.add_argument("--steps-per-epoch", type=int, default=3000)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--memory-gb", type=float, default=16)
    a = p.parse_args()
    cohort = load_canonical_cohort(a.cohort_manifest, a.cohort_sha256)
    raw_train, raw_train_audit = None, None
    if a.train_population == "all_canonical_raw":
        raw_train, raw_train_audit = authoritative_diagnostic_videos(cohort.index[cohort.eligible_corrected_train])
        tr = study_rows(raw_train, "train", ALL_SEGMENTS, cohort=cohort)
    else:
        tr = study_rows(a.train_videos, "train", ALL_SEGMENTS, cohort=cohort)
    va = study_rows(a.val_videos, "val", ALL_SEGMENTS, cohort=cohort)
    va, raw_val_audit = with_authoritative_diagnostic_inputs(va)
    assert_patient_disjoint(tr.set_index("uid"), va.set_index("uid"))
    if not len(tr) or not len(va):
        raise ValueError("Canonical train/validation cohorts must both be nonempty")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    source_videos = {}
    for split, rows, paths in (("train", tr, a.train_videos), ("val", va, a.val_videos)):
        if split == "val":
            source, _ = authoritative_diagnostic_videos(rows.uid)
        elif raw_train is not None:
            source = raw_train.copy()
        else:
            source = pd.concat([pd.read_parquet(f) for f in paths], ignore_index=True).drop_duplicates("FileName")
        # Retain precisely the authoritative-diagnostic filenames returned by
        # study_rows, not every row sharing a selected study identifier.
        allowed_files = {f for files in rows.files for f in files}
        source = source[source.FileName.isin(allowed_files)].copy()
        source["canonical_patient_hash"] = source.StudyInstanceUID.map(rows.set_index("uid").patient_id_anon)
        path = out / f"{split}_videos.parquet"
        source.to_parquet(path, index=False)
        source_videos[split] = str(path.resolve())
        rows.to_parquet(out / f"{split}_study_labels.parquet", index=False)
        rows[["uid", "canonical_patient_hash"]].rename(columns={"uid": "StudyInstanceUID"}).to_parquet(out / f"{split}_study_ids.parquet", index=False)
    command = ["python", "integrated_study.py", "train", "--checkpoint", str(Path(a.checkpoint).resolve()),
               "--cohort-manifest", str(Path(a.cohort_manifest).resolve()), "--cohort-sha256", a.cohort_sha256,
               "--train-videos", source_videos["train"], "--val-videos", source_videos["val"],
               "--out", str((out / "run").resolve()), "--mask-manifest", str(Path(a.mask_manifest).resolve()),
               "--decoder-variant", a.decoder_variant, "--multilayer-blocks", "5,11,17",
               "--train-blocks", str(a.train_blocks), "--epochs", str(a.epochs),
               "--steps-per-epoch", str(a.steps_per_epoch), "--study-batch-size", "2",
               "--graph-view-budget", "12", "--optimizer-studies", "8",
               "--severity-loss", "mae_ccc", "--ccc-weight", "0.1", "--binary-weight", "0.3",
               "--encoder-lr", "0.000001", "--head-lr", "0.0001", "--full-res", "224", "--crop-res", "224",
               "--max-views", "12", "--crops-per-group", "1", "--mask-weight", "0.2",
               "--validation-input-protocol", "raw_diagnostic", "--mask-every", "4",
               "--device", a.device, "--memory-gb", str(a.memory_gb), "--workers", "4", "--threads", "4", "--wandb"]
    planned_visits = min(a.steps_per_epoch or len(tr), len(tr))*a.epochs
    manifest = {"status": "prepared, not launched; GPU allocation and representative timing/memory benchmark required",
                "model": "one shared encoder, own masks/crops, all18 heads, at most2encoder passes per deployment study",
                "groups": list(ALL_SEGMENTS), "canonical_cohort_path": cohort.attrs["path"],
                "canonical_cohort_sha256": cohort.attrs["sha256"],
                "ancestry_audit_complete": cohort.attrs["ancestry_audit_complete"],
                "target_gates_claimed": False, "test_used": False,
                "checkpoint": str(Path(a.checkpoint).resolve()), "checkpoint_sha256": sha256_file(a.checkpoint),
                "mask_manifest": str(Path(a.mask_manifest).resolve()), "mask_manifest_sha256": sha256_file(a.mask_manifest),
                "train": cohort_summary(tr), "val": cohort_summary(va),
                "training_population": a.train_population, "training_raw_input_audit": raw_train_audit,
                "validation_raw_input_audit": raw_val_audit,
                "selection": "mean validation Pearson r of all four distal segments; finite r required for each; all18 macroAUROC reported",
                "severity_loss": "normalized MAE+0.1per-segment across-study CCC+0.3per-segment-threshold BCE",
                "sampling": "first up-to12 filename-sorted diagnostic videos per study; uniform16 across native frames, FPS recorded, no15FPS normalization claim",
                "training_budget": {"epochs": a.epochs, "study_visits_cap_per_epoch": a.steps_per_epoch,
                                    "planned_study_visits": planned_visits, "study_graph_batch": 2,
                                    "note": "Each capped epoch samples the shuffled complete eligible training pool; this is not3fullpasses through every study"},
                "command": command}
    write_json_atomic(out / "preparation.json", manifest)
    (out / "prepared_command.sh").write_text(shlex.join(command)+"\n")
    rows = []
    for split, data in (("train", tr), ("val", va)):
        for group in ALL_SEGMENTS:
            y = data[f"{group}_stenosis"].to_numpy(float)
            observed = np.isfinite(y)
            rows.append({"split": split, "segment": group, "observed": int(observed.sum()),
                         "stenosis_present": int((y[observed] > 0).sum()),
                         "binary_positive": int((y[observed] >= (50 if group == "left_main" else 70)).sum())})
    pd.DataFrame(rows).to_csv(out / "label_support.csv", index=False)
    print(json.dumps({"prepared": str(out.resolve()), "train_studies": len(tr), "val_studies": len(va),
                      "planned_study_visits": planned_visits, "ancestry_audit_complete": cohort.attrs["ancestry_audit_complete"],
                      "launched": False}), flush=True)


if __name__ == "__main__":
    main()
