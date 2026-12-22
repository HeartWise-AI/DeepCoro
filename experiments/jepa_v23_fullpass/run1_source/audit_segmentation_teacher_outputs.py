"""Independently verify saved teacher probabilities, votes and paired estimands."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_segmentation_teachers import GROUPS, atomic_json, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    prepared = json.loads(Path(args.preparation).read_text())
    root, out = Path(args.benchmark), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/"audit.json").exists():
        raise FileExistsError("Completed output audits are immutable")
    manifest = json.loads((root/"manifest.json").read_text())
    if manifest["state"] != "complete" or manifest["comparison_fingerprint"] != prepared["comparison_fingerprint"]:
        raise ValueError("Benchmark is incomplete or its pinned protocol differs")
    samples = prepared["samples"][:4] if manifest["command"] == "smoke" else prepared["samples"]
    records = json.loads((root/"case_records.json").read_text())
    by_case = {(r["condition"], r["sample_id"]):r for r in records}
    expected = {(condition, s["sample_id"]) for condition in ("released7", "adapted3") for s in samples}
    if len(by_case) != len(records) or set(by_case) != expected:
        raise ValueError("Teacher cases do not cover the identical pinned image set exactly")
    counts = {condition:{group:[] for group in GROUPS} for condition in ("released7", "adapted3")}
    max_mass_error, quantized_hard_disagreements, pixel_total, total_bytes = 0., 0, 0, 0
    for sample in samples:
        if sha(sample["input"]) != sample["input_sha256"]:
            raise ValueError("Pinned public image/target bytes changed")
        with np.load(sample["input"]) as z:
            target = z["target"]
        for condition, member_count in (("released7", 7), ("adapted3", 3)):
            record = by_case[(condition, sample["sample_id"])]
            path = Path(record["probability_npz"])
            if sha(path) != record["probability_npz_sha256"] or record["input_sha256"] != sample["input_sha256"]:
                raise ValueError("Saved teacher outputs changed or were paired with another input")
            with np.load(path) as z:
                probability, prediction = z["probabilities"], z["prediction"]
                agreement, votes, members = z["agreement"], z["agreement_vote_count"], z["member_predictions"]
            if probability.shape != (26, *target.shape) or probability.dtype != np.float16:
                raise ValueError("Saved teacher probabilities have wrong class order/shape/storage dtype")
            if members.shape != (member_count, *target.shape) or prediction.shape != target.shape:
                raise ValueError("Actual member count or spatial output shape differs")
            if not np.isfinite(probability).all() or probability.min() < 0 or probability.max() > 1:
                raise ValueError("Nonfinite or out-of-range teacher probabilities")
            if prediction.max() > 25 or members.max() > 25:
                raise ValueError("A separate stenosis channel was mixed into anatomical labels")
            expected_votes = (members == prediction[None]).sum(0)
            if not np.array_equal(votes, expected_votes):
                raise ValueError("Agreement vote numerator is inconsistent with actual member labels")
            if not np.allclose(agreement.astype(np.float32), expected_votes/member_count, atol=3e-4, rtol=0):
                raise ValueError("Agreement is not the fraction agreeing with mean-logit ensemble argmax")
            mass_error = float(np.abs(probability.sum(0, dtype=np.float32)-1).max())
            if mass_error > .005 or record["normalization_max_abs_error_before_fp16"] > 2e-6:
                raise ValueError("Saved/compute teacher probability normalization is invalid")
            max_mass_error = max(max_mass_error, mass_error)
            quantized_hard_disagreements += int((probability.argmax(0) != prediction).sum())
            pixel_total += prediction.size
            total_bytes += path.stat().st_size
            for group, classes in GROUPS.items():
                pred, truth = np.isin(prediction, classes), np.isin(target, classes)
                counts[condition][group].append([int((pred & truth).sum()), int(pred.sum()), int(truth.sum())])
    reported = pd.read_csv(root/"distal_summary.csv").set_index(["condition", "group"])
    rng = np.random.default_rng(20261029)
    draws = rng.integers(0, len(samples), size=(1000, len(samples)))
    comparisons = []
    for group in GROUPS:
        estimates, bootstrap = {}, {}
        for condition in counts:
            values = np.asarray(counts[condition][group], dtype=np.int64)
            aggregate = values.sum(0)
            pooled = 2*aggregate[0]/(aggregate[1]+aggregate[2]) if aggregate[1]+aggregate[2] else np.nan
            if not np.isclose(pooled, reported.loc[(condition, group), "pooled_dice"], rtol=0, atol=1e-12, equal_nan=True):
                raise ValueError("Pooled Dice summary does not match independently reloaded masks")
            summed = values[draws].sum(1)
            bootstrap[condition] = np.divide(2*summed[:, 0], summed[:, 1]+summed[:, 2], out=np.full(1000, np.nan), where=summed[:, 1]+summed[:, 2] > 0)
            estimates[condition] = pooled
        delta = bootstrap["adapted3"]-bootstrap["released7"]
        finite = delta[np.isfinite(delta)]
        comparisons.append({"group": group, "released7_pooled_dice": estimates["released7"], "adapted3_pooled_dice": estimates["adapted3"],
                            "adapted_minus_released": estimates["adapted3"]-estimates["released7"],
                            "paired_image_bootstrap_delta_low": float(np.percentile(finite, 2.5)) if len(finite) else np.nan,
                            "paired_image_bootstrap_delta_high": float(np.percentile(finite, 97.5)) if len(finite) else np.nan})
    pd.DataFrame(comparisons).to_csv(out/"paired_image_bootstrap.csv", index=False)
    audit = {"state": "complete", "comparison_fingerprint": prepared["comparison_fingerprint"], "images_per_condition": len(samples),
             "verified_probability_files": len(records), "actual_member_mask_counts": {"released7": 7, "adapted3": 3},
             "all_probability_hashes_shapes_finiteness_normalization_votes_verified": True,
             "max_probability_mass_error_after_fp16_storage": max_mass_error,
             "fp16_probability_argmax_differs_from_saved_float32_meanlogit_argmax_pixels": quantized_hard_disagreements,
             "total_condition_image_pixels": pixel_total, "probability_storage_bytes": total_bytes,
             "hard_mask_definition": "saved full-precision mean-logit argmax; never replace it by argmax after probability fp16 quantization",
             "pooled_dice_all200_images_independently_recomputed": True,
             "bootstrap": "1000 paired image resamples seed20261029; no patient grouping available, descriptive only; adapted checkpoints selected using this val split",
             "teacher_patient_ancestry_verified": False, "corrected_MHI_reference_gate_met": False,
             "source_sha256": sha(__file__), "benchmark_manifest_sha256": sha(root/"manifest.json")}
    atomic_json(out/"audit.json", audit)
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
