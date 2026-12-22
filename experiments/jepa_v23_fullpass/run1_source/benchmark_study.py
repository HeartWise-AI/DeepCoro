"""Compare frozen predictions on one canonical patient cohort and input protocol.

This command evaluates already-selected models. It never chooses a checkpoint
or model using test scores. Each --model is NAME=PREDICTIONS and each --manifest
is NAME=JSON. A missing/unverified input manifest prevents matched-input claims.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from evaluate_study import (DEFAULT_LABELS, evaluate_segments, figures, join_cohort,
                            read_labels, read_predictions)
from experiment_protocol import (DISTAL, STENOSIS_SEGMENTS, confidence_interval, file_sha256,
                                 git_revision, load_canonical_cohort,
                                 patient_bootstrap_indices, snapshot_sources, threshold, write_json_atomic)

def named_paths(values):
    result = {}
    for item in values:
        name, separator, path = item.partition("=")
        if not separator or not name or name in result or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
            raise ValueError("Use unique simple NAME=PATH arguments")
        result[name] = Path(path)
    return result


def verify_input_manifests(paths, prediction_paths, studies):
    """Compare actual ordered input lists; never accept a claimed hash alone."""
    reports, mappings = {}, {}
    for name, prediction in prediction_paths.items():
        if name not in paths:
            reports[name] = {"verified": False, "reason": "No input manifest supplied"}
            continue
        path = paths[name]
        manifest = json.loads(path.read_text())
        if manifest.get("state") != "complete":
            raise ValueError(f"{name}: input/inference manifest is not complete")
        recorded_digest = manifest.get("runtime", {}).get("predictions_sha256")
        if recorded_digest != file_sha256(prediction):
            raise ValueError(f"{name}: prediction hash does not match completed inference")
        mapping = {}
        for row in manifest["studies"]:
            uid, videos = str(row["StudyInstanceUID"]), tuple(row["FileNames"])
            if uid in mapping or not videos or len(set(videos)) != len(videos):
                raise ValueError(f"{name}: duplicate studies/videos or an empty bag")
            mapping[uid] = videos
        if not set(studies).issubset(mapping):
            raise ValueError(f"{name}: compared studies absent from input manifest")
        mappings[name] = {str(uid): mapping[str(uid)] for uid in studies}
        digest = hashlib.sha256(json.dumps(mappings[name], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        reports[name] = {"verified": True, "manifest_sha256": file_sha256(path),
                         "compared_study_video_sets_sha256": digest,
                         "compared_videos": sum(map(len, mappings[name].values())),
                         "description": manifest.get("input_protocol"),
                         "checkpoint_sha256": manifest.get("checkpoint_sha256")}
    verified = len(mappings) == len(prediction_paths)
    if len(mappings) > 1:
        reference = next(iter(mappings.values()))
        verified = verified and all(reference == mapping for mapping in mappings.values())
    return {"same_raw_video_bags_verified": verified, "models": reports,
            "scope": "Same ordered source videos; model-specific frame sampling and normalization remain distinct"}


def align_frozen_cohorts(cohorts, expected_studies=None):
    """Missing predictions cannot silently shrink the primary comparison."""
    memberships = {name: set(c.uid) for name, c in cohorts.items()}
    expected = set(expected_studies) if expected_studies is not None else next(iter(memberships.values()))
    if not expected:
        raise ValueError("The frozen comparison cohort is empty")
    for name, members in memberships.items():
        missing = expected - members
        if missing:
            raise ValueError(f"{name}: {len(missing)} frozen-cohort studies lack predictions/observed labels")
        if expected_studies is None and members != expected:
            raise ValueError("Model cohorts differ; supply an outcome-independent frozen study manifest")
    return {name: c[c.uid.isin(expected)].copy() for name, c in cohorts.items()}, sorted(expected)


def paired_macro(cohorts, groups, n_bootstrap, seed):
    """One patient resample shared by every model and every segment.

    Missing clinical labels are excluded per segment, never imputed to normal.
    Replicates lacking either class for any segment are reported as undefined;
    the macro estimand always contains the same specified segments.
    """
    names = list(cohorts)
    common = sorted(set.intersection(*(set(c.uid) for c in cohorts.values())))
    if not common:
        raise ValueError("No common study cohort")
    first = cohorts[names[0]].drop_duplicates("uid").set_index("uid").loc[common]
    patients = first.patient_id_anon.to_numpy()
    target = np.stack([first[f"{g}_stenosis"].to_numpy(dtype=float) for g in groups], axis=1)
    observed = np.isfinite(target)
    y = target >= np.asarray([threshold(g) for g in groups])
    probabilities = []
    for name in names:
        frame = cohorts[name]
        meta = frame.drop_duplicates("uid").set_index("uid").loc[common]
        if not np.array_equal(meta.patient_id_anon.to_numpy(), patients):
            raise ValueError("Canonical patient grouping differs across models")
        p = frame.pivot(index="uid", columns="group", values="pred_bin").reindex(index=common, columns=groups).to_numpy(dtype=float)
        if not np.isfinite(p[observed]).all():
            raise ValueError(f"{name}: missing predictions for observed clinical labels")
        probabilities.append(p)
    probabilities = np.stack(probabilities)

    def calculate(indices):
        scores = np.empty((len(names), len(groups)))
        for j in range(len(groups)):
            keep = indices[observed[indices, j]]
            if len(keep) == 0 or np.unique(y[keep, j]).size != 2:
                return np.full(len(names), np.nan)
            for k in range(len(names)):
                scores[k, j] = roc_auc_score(y[keep, j], probabilities[k, keep, j])
        return scores.mean(axis=1)

    point = calculate(np.arange(len(common)))
    samples = np.asarray([calculate(i) for i in patient_bootstrap_indices(patients, n_bootstrap, seed)])
    models = {name: {"macro_auroc": point[k], "ci": confidence_interval(samples[:, k])} for k, name in enumerate(names)}
    comparisons = {}
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            ci = confidence_interval(samples[:, a] - samples[:, b])
            comparisons[f"{names[a]}_minus_{names[b]}"] = {"difference": point[a] - point[b], "ci": ci,
                "noninferiority_margin": -0.02, "statistical_noninferiority": bool(np.isfinite(ci[0]) and ci[0] > -.02)}
    return {"studies": len(common), "patients": len(set(patients)), "segments": list(groups),
            "observed_labels_per_segment": dict(zip(groups, observed.sum(axis=0).tolist())),
            "models": models, "paired_comparisons": comparisons,
            "valid_bootstraps": int(np.isfinite(samples).all(axis=1).sum()),
            "undefined_bootstraps": int((~np.isfinite(samples).all(axis=1)).sum())}, common


def comparative_figures(cohorts, tables, out):
    names = list(cohorts)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for i, name in enumerate(names):
        table = tables[name].set_index("segment").loc[list(DISTAL)]
        x = np.arange(len(DISTAL)) + (i - (len(names)-1)/2) * .8/len(names)
        axes[0].bar(x, table.pearson_r, width=.8/len(names), label=name)
        axes[0].vlines(x, table.pearson_r_lo, table.pearson_r_hi, color="black", linewidth=.8)
        d = cohorts[name]
        for segment in DISTAL:
            rows = d[d.group == segment]
            y = rows.target >= threshold(segment)
            if y.nunique() == 2:
                fpr, tpr, _ = roc_curve(y, rows.pred_bin)
                axes[1].plot(fpr, tpr, label=f"{name}: {segment}", linewidth=1.2)
    axes[0].set_xticks(np.arange(len(DISTAL)), DISTAL, rotation=15)
    axes[0].axhline(.5, color="gray", linestyle="--")
    axes[0].set_ylabel("Severity Pearson r with patient-bootstrap 95% CI")
    axes[0].legend()
    axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--")
    axes[1].set(xlabel="False-positive rate", ylabel="True-positive rate", title="Distal binary stenosis ROC curves")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(out / "comparison.png", dpi=160); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", action="append", required=True, help="NAME=PREDICTIONS, repeat for each frozen model")
    p.add_argument("--manifest", action="append", default=[], help="NAME=completed inference manifest")
    p.add_argument("--study-manifest", type=Path, help="Frozen outcome-independent study/input manifest; every model must cover it")
    p.add_argument("--cohort-manifest", type=Path, required=True)
    p.add_argument("--cohort-sha256", required=True)
    p.add_argument("--labels", default=DEFAULT_LABELS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--protocol-name", required=True)
    p.add_argument("--wandb", action="store_true")
    args = p.parse_args(); started = time.monotonic()
    if args.bootstrap < 100:
        raise ValueError("At least 100 patient-bootstrap replicates are required")
    if (args.out / "summary.json").exists():
        raise FileExistsError("Completed comparison exists; use a fresh output directory")
    sources = snapshot_sources(args.out, [Path(__file__), Path(__file__).with_name("evaluate_study.py"),
                                         Path(__file__).with_name("experiment_protocol.py")])
    paths, manifests = named_paths(args.model), named_paths(args.manifest)
    labels = read_labels(args.labels)
    canonical = load_canonical_cohort(args.cohort_manifest, args.cohort_sha256)
    cohorts, counts = {}, {}
    # The source contains other report columns too; retain the predefined 18-head estimand.
    groups = list(STENOSIS_SEGMENTS)
    if any(f"{g}_stenosis" not in labels for g in groups):
        raise ValueError("Missing a predefined stenosis label column")
    for name, path in paths.items():
        pred = read_predictions(path)
        coverage = pred.groupby("uid").group.agg(set)
        if not coverage.map(lambda value: value == set(groups)).all():
            raise ValueError(f"{name}: incomplete or extra segment prediction coverage")
        cohorts[name], counts[name] = join_cohort(pred, labels, "test", canonical)
    expected = None
    if args.study_manifest:
        frozen = json.loads(args.study_manifest.read_text())
        requested = [str(row["StudyInstanceUID"]) for row in frozen["studies"]]
        if len(requested) != len(set(requested)) or not set(requested).issubset(canonical.index):
            raise ValueError("Frozen study manifest has duplicates or unknown study IDs")
        expected = [uid for uid in requested if canonical.loc[uid, "eligible_corrected_test"]]
    cohorts, common = align_frozen_cohorts(cohorts, expected)
    inputs = verify_input_manifests(manifests, paths, common)
    args.out.mkdir(parents=True, exist_ok=True)
    tables = {}
    for name, cohort in cohorts.items():
        print(f"Evaluating {name}: {len(common)} shared canonical studies", flush=True)
        tables[name] = evaluate_segments(cohort, args.bootstrap, args.seed)
        directory = args.out / name; directory.mkdir(exist_ok=True)
        tables[name].to_csv(directory / "per_segment.csv", index=False)
        figures(cohort, tables[name], directory, name)
    macro, _ = paired_macro(cohorts, groups, args.bootstrap, args.seed)
    comparative_figures(cohorts, tables, args.out)
    summary = {"protocol": args.protocol_name, "canonical_cohort": dict(canonical.attrs),
               "source_counts": counts, "input_protocol_audit": inputs, "paired_macro": macro,
               "bootstrap_unit": "canonical patient", "bootstrap_replicates": args.bootstrap, "seed": args.seed,
               "prediction_sha256": {name: file_sha256(path) for name, path in paths.items()},
               "frozen_study_manifest_sha256": file_sha256(args.study_manifest) if args.study_manifest else None,
               "label_sha256": file_sha256(args.labels), "git_commit": git_revision(Path(__file__).resolve().parents[2]),
               "source_snapshot": sources,
               "checkpoint_selection": "Frozen before this evaluation; no test-based selection or averaging",
               "deployment_gate_certified": False, "full_objective_met": False,
               "ancestry_limitation": "Documented exposure excluded; remaining unresolved ancestry prevents a fully audited no-exposure claim",
               "elapsed_seconds": time.monotonic() - started}
    if args.wandb:
        import wandb
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step1-benchmark", job_type="canonical-comparison",
                         name=args.protocol_name, config={"bootstrap_replicates": args.bootstrap, "cohort_sha256": args.cohort_sha256,
                                                        "seed": args.seed, "git_commit": summary["git_commit"], "inputs": inputs})
        run.log({"comparison": wandb.Image(str(args.out / "comparison.png")),
                 **{f"{name}/metrics": wandb.Table(dataframe=table) for name, table in tables.items()},
                 **{f"{name}/scatter": wandb.Image(str(args.out / name / "distal_scatter.png")) for name in tables}})
        run.summary.update(macro)
        run.summary["full_objective_met"] = False
        summary["wandb_url"] = run.url; run.finish()
    write_json_atomic(args.out / "summary.json", summary)
    print(json.dumps(macro, indent=2), flush=True)


if __name__ == "__main__":
    main()
