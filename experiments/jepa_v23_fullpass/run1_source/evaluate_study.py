"""Patient-bootstrap study evaluation, with validation-only variant selection.

Examples (from experiments/step3):
  python evaluate_study.py --runs ft_mil5_a ft_mil5_b ft_mil5_c ft_mil5_d \
      --out eval_mil5 --bootstrap 1000 --wandb
  python evaluate_study.py --runs ft_all18w_c --out eval_run24 --compare-clip

Candidates are selected using validation severity correlations before any test
prediction file is read. Missing predictions, missing labels, and unidentified
patients are never silently converted to normal findings or a synthetic patient.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiment_protocol import (DISTAL, confidence_interval, file_sha256,
                                 git_revision, known_patient_mask,
                                 patient_bootstrap_indices, pearson, threshold,
                                 write_json_atomic, load_canonical_cohort,
                                 apply_canonical_cohort, snapshot_sources)

DEFAULT_LABELS = "/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2017-2024_VIDEO_LEVEL_with_status_and_split.parquet"


def read_predictions(path):
    p = pd.read_parquet(path)
    required = {"uid", "group", "pred_sev", "pred_bin"}
    if not required.issubset(p.columns) and any(c.endswith("_sev") for c in p.columns):
        if "StudyInstanceUID" in p:
            p = p.set_index("StudyInstanceUID")
        if p.index.name not in {"StudyInstanceUID", "uid"}:
            raise ValueError(f"{path}: wide predictions require an explicit study index")
        if not p.index.is_unique:
            raise ValueError(f"{path}: duplicate study predictions; implicit ensembling is forbidden")
        groups = [c[:-4] for c in p if c.endswith("_sev")]
        if any(f"{g}_bin" not in p for g in groups):
            raise ValueError(f"{path}: a severity output lacks its binary probability")
        p = pd.concat([pd.DataFrame({"uid": p.index, "group": g,
                                    "pred_sev": p[f"{g}_sev"].to_numpy(),
                                    "pred_bin": p[f"{g}_bin"].to_numpy()}) for g in groups], ignore_index=True)
    if not required.issubset(p.columns):
        raise ValueError(f"{path}: missing columns {required - set(p.columns)}")
    if p.duplicated(["uid", "group"]).any():
        raise ValueError(f"{path}: duplicate study/segment predictions; implicit ensembling is forbidden")
    if not np.isfinite(p[["pred_sev", "pred_bin"]].to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: nonfinite predictions")
    if not p.pred_bin.between(0, 1).all():
        raise ValueError(f"{path}: binary predictions must be probabilities")
    return p


def prediction_path(directory, split):
    """Accept either explicit study matrices or the historical long-form filename."""
    paths = [Path(directory) / f"{split}_{suffix}.parquet" for suffix in ("video_preds", "predictions")]
    present = [p for p in paths if p.exists()]
    if len(present) != 1:
        raise ValueError(f"{directory}: expected exactly one {split} prediction file, found {len(present)}")
    return present[0]


def read_labels(path):
    df = pd.read_parquet(path)
    needed = ["StudyInstanceUID", "patient_id_anon", "Split"] + [c for c in df if c.endswith("_stenosis")]
    df = df[needed]
    # Reject inconsistent repeated study metadata instead of selecting an arbitrary video.
    conflicts = df.groupby("StudyInstanceUID").nunique(dropna=False).gt(1).any(axis=1)
    if conflicts.any():
        raise ValueError(f"{int(conflicts.sum())} studies have inconsistent labels/identity/split metadata")
    df = df.drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID")
    df.patient_id_anon = df.patient_id_anon.astype("string").str.strip()
    known = df.loc[known_patient_mask(df.patient_id_anon)]
    crossed = known.groupby("patient_id_anon").Split.nunique().gt(1)
    if crossed.any():
        raise ValueError(f"{int(crossed.sum())} identified patients occur in multiple splits")
    return df


def join_cohort(pred, labels, split, canonical=None):
    unknown = set(pred.uid) - set(labels.index)
    if unknown:
        raise ValueError(f"{len(unknown)} predicted studies have no metadata")
    lab = labels.loc[pred.uid.unique()]
    if not lab.Split.eq(split).all():
        raise ValueError(f"Expected {split} predictions, found other splits")
    counts = {"predicted_studies": len(lab)}
    if canonical is None:
        counts["excluded_unknown_patient_studies"] = int((~known_patient_mask(lab.patient_id_anon)).sum())
        lab = lab.loc[known_patient_mask(lab.patient_id_anon)]
        counts["canonical_grouping_verified"] = False
    else:
        counts["original_anonymous_id_missing_studies"] = int((~known_patient_mask(lab.patient_id_anon)).sum())
        lab, audit = apply_canonical_cohort(lab, canonical, split)
        counts.update(audit, canonical_grouping_verified=True)
    joined = pred.merge(lab, left_on="uid", right_index=True, validate="many_to_one")
    joined["target"] = [row[f"{row['group']}_stenosis"] for _, row in joined.iterrows()]
    counts["excluded_missing_label_rows"] = int(joined.target.isna().sum())
    joined = joined[joined.target.notna()].copy()
    counts.update(studies=int(joined.uid.nunique()), patients=int(joined.patient_id_anon.nunique()))
    return joined, counts


def select_candidate(run_dirs, labels, groups, canonical=None):
    rows = []
    for directory in run_dirs:
        pred = read_predictions(prediction_path(directory, "val"))
        cohort, counts = join_cohort(pred, labels, "val", canonical)
        if not set(groups).issubset(set(cohort.group)):
            raise ValueError(f"{directory}: missing a selection segment")
        correlations = {g: pearson(d.target, d.pred_sev) for g in groups for d in [cohort[cohort.group == g]]}
        if not np.isfinite(list(correlations.values())).all():
            raise ValueError(f"{directory}: validation selection metric is undefined")
        rows.append({"run": str(directory), "mean_validation_r": float(np.mean(list(correlations.values()))),
                     **{f"r_{g}": value for g, value in correlations.items()}, **counts})
    table = pd.DataFrame(rows).sort_values(["mean_validation_r", "run"], ascending=[False, True])
    return Path(table.iloc[0].run), table


def metric_values(y, p, b, cut):
    y, p, b = (np.asarray(x, dtype=float) for x in (y, p, b))
    disease = y > 0
    binary = y >= cut
    return {"pearson_r": pearson(y, p), "mae": float(np.abs(y - p).mean()),
            "pearson_r_stenosis_present": pearson(y[disease], p[disease]),
            "mae_stenosis_present": float(np.abs(y[disease] - p[disease]).mean()) if disease.any() else float("nan"),
            "auroc": float(roc_auc_score(binary, b)) if 0 < binary.sum() < len(binary) else float("nan")}


def evaluate_segments(cohort, n_bootstrap, seed):
    rows = []
    for group, d in cohort.groupby("group", sort=False):
        y, p, b = d.target.to_numpy(), d.pred_sev.to_numpy(), d.pred_bin.to_numpy()
        cut = threshold(group)
        point = metric_values(y, p, b, cut)
        samples = {name: [] for name in point}
        for indices in patient_bootstrap_indices(d.patient_id_anon.to_numpy(), n_bootstrap, seed):
            for name, value in metric_values(y[indices], p[indices], b[indices], cut).items():
                samples[name].append(value)
        row = {"segment": group, "n_studies": len(d), "n_patients": d.patient_id_anon.nunique(),
               "n_stenosis_present": int((y > 0).sum()), "n_binary_positive": int((y >= cut).sum()),
               "binary_threshold": cut, **point}
        for name, values in samples.items():
            row[name + "_lo"], row[name + "_hi"] = confidence_interval(values)
            row[name + "_valid_bootstraps"] = int(np.isfinite(values).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def paired_clip(cohort, n_bootstrap, seed, prediction_path=None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "step1"))
    from baseline_clip import load_with_labels, SEGS
    if set(cohort.group) != set(SEGS):
        raise ValueError("Macro noninferiority requires predictions for all 18 specified segments")
    if prediction_path is None:
        clip = load_with_labels()
        clip = clip[(clip.status == "diagnostic") & (clip.Split == "test")].drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID")
        clip = clip.rename(columns={f"{s}_stenosis_binary_pred": f"{s}_bin" for s in SEGS})
        protocol = "historical bags: first video diagnostic; other bag videos may be POST_PCI"
    else:
        clip = pd.read_parquet(prediction_path)
        if "StudyInstanceUID" in clip:
            clip = clip.set_index("StudyInstanceUID")
        if not clip.index.is_unique:
            raise ValueError("Duplicate CLIP study predictions")
        protocol = "supplied diagnostic-only prediction file; verify accompanying input manifest"
    matrix = cohort.pivot(index="uid", columns="group", values="pred_bin")
    common = matrix.index.intersection(clip.index)
    matrix, clip = matrix.loc[common, SEGS], clip.loc[common]
    labels = cohort.drop_duplicates("uid").set_index("uid").loc[common]
    patients = labels.patient_id_anon.to_numpy()
    target = np.stack([labels[f"{s}_stenosis"].to_numpy(dtype=float) for s in SEGS], axis=1)
    observed = np.isfinite(target)
    y = target >= np.array([threshold(s) for s in SEGS])
    pc = np.stack([clip[f"{s}_bin"].to_numpy() for s in SEGS], axis=1)
    pm = matrix.to_numpy()
    if not np.isfinite(pm[observed]).all():
        raise ValueError("Incomplete segment coverage on paired test cohort")
    if not np.isfinite(pc).all():
        raise ValueError("Nonfinite CLIP prediction in paired cohort")
    def macro_pair(idx):
        # Fixed segment set in every replicate. Never drop rare segments to change the estimand.
        pairs = []
        for j in range(len(SEGS)):
            keep = idx[observed[idx, j]]
            if len(keep) == 0 or np.unique(y[keep, j]).size != 2:
                return np.nan, np.nan
            pairs.append((roc_auc_score(y[keep, j], pm[keep, j]), roc_auc_score(y[keep, j], pc[keep, j])))
        return tuple(np.mean(pairs, axis=0))
    point = macro_pair(np.arange(len(common)))
    replicates = np.asarray([macro_pair(i) for i in patient_bootstrap_indices(patients, n_bootstrap, seed)])
    ci = confidence_interval(replicates[:, 0] - replicates[:, 1])
    return {"studies": len(common), "patients": int(pd.Series(patients).nunique()),
            "segments": SEGS, "macro_auroc_model": point[0], "macro_auroc_clip": point[1],
            "difference": point[0] - point[1], "difference_ci": ci,
            "noninferior_point_and_ci": bool(np.isfinite(ci[0]) and ci[0] > -0.02),
            "baseline_input_protocol": protocol,
            "matched_input_gate_verified": False,
            "baseline_prediction_sha256": file_sha256(prediction_path) if prediction_path else None,
            "valid_bootstraps": int(np.isfinite(replicates).all(1).sum())}


def figures(cohort, metrics, out, name):
    distal = [g for g in DISTAL if g in set(cohort.group)]
    fig, axs = plt.subplots(1, len(distal), figsize=(4 * len(distal), 4), squeeze=False)
    by_segment = metrics.set_index("segment")
    for ax, group in zip(axs[0], distal):
        d, m = cohort[cohort.group == group], by_segment.loc[group]
        ax.scatter(d.target, d.pred_sev, s=7, alpha=0.25, color="#315d90", rasterized=True)
        ax.plot([0, 100], [0, 100], color="#aaaaaa", linestyle="--", linewidth=1)
        ax.set(title=f"{group}\nr={m.pearson_r:.3f} [{m.pearson_r_lo:.3f}, {m.pearson_r_hi:.3f}]",
               xlabel="Reported stenosis (%)", ylabel="Predicted stenosis (%)")
    fig.suptitle(f"{name}: identified test patients; patient-bootstrap 95% CI")
    fig.tight_layout(); fig.savefig(out / "distal_scatter.png", dpi=150); plt.close(fig)
    fig, axs = plt.subplots(1, 2, figsize=(max(10, len(metrics) * .7), 4.5))
    x = np.arange(len(metrics))
    for ax, metric, title in zip(axs, ["pearson_r", "auroc"], ["Severity Pearson r", "Binary head AUROC"]):
        ax.bar(x, metrics[metric], color="#315d90")
        ax.vlines(x, metrics[metric + "_lo"], metrics[metric + "_hi"], color="black", lw=1)
        ax.set_xticks(x, metrics.segment, rotation=65, ha="right"); ax.set_title(title)
    axs[0].axhline(.5, color="#b44734", linestyle="--", linewidth=1)
    fig.tight_layout(); fig.savefig(out / "per_segment.png", dpi=150); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels", default=DEFAULT_LABELS)
    parser.add_argument("--cohort-manifest", type=Path, help="Frozen canonical identity and ancestor-exposure audit")
    parser.add_argument("--cohort-sha256", help="Expected SHA256 of the frozen canonical audit")
    parser.add_argument("--selection-groups", default=",".join(DISTAL))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compare-clip", action="store_true")
    parser.add_argument("--clip-predictions", type=Path, help="Matched diagnostic-only baseline matrix; needs --compare-clip")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args(); t0 = time.time()
    if args.bootstrap < 100:
        raise ValueError("Use at least 100 bootstrap replicates (1000 for reported results)")
    if (args.out / "summary.json").exists():
        raise FileExistsError("Evaluation already exists; use a new output directory")
    args.out.mkdir(parents=True, exist_ok=True)
    sources = snapshot_sources(args.out, [Path(__file__), Path(__file__).with_name("experiment_protocol.py")])
    labels = read_labels(args.labels)
    canonical = load_canonical_cohort(args.cohort_manifest, args.cohort_sha256) if args.cohort_manifest else None
    selected, selection = select_candidate(args.runs, labels, args.selection_groups.split(","), canonical)
    selection.to_csv(args.out / "validation_selection.csv", index=False)
    # Persist the decision before opening any candidate's test predictions.
    write_json_atomic(args.out / "selection.json", {"selected_run": str(selected), "groups": args.selection_groups.split(","),
                                                  "score": float(selection.iloc[0].mean_validation_r), "source": "validation only"})
    selected_test = prediction_path(selected, "test")
    pred = read_predictions(selected_test)
    cohort, counts = join_cohort(pred, labels, "test", canonical)
    metrics = evaluate_segments(cohort, args.bootstrap, args.seed)
    metrics.to_csv(args.out / "per_segment.csv", index=False)
    figures(cohort, metrics, args.out, selected.name)
    paired = paired_clip(cohort, args.bootstrap, args.seed, args.clip_predictions) if args.compare_clip else None
    by_segment = metrics.set_index("segment")
    distal_gate = all(g in by_segment.index and by_segment.loc[g, "pearson_r"] > .5 for g in DISTAL)
    summary = {"selected_run": str(selected), "cohort": counts, "bootstrap_unit": "patient", "bootstrap_replicates": args.bootstrap,
               "seed": args.seed, "paired_clip": paired, "four_distal_point_targets_met": distal_gate,
               "deployment_gate_eligible": False,
               "deployment_note": "MIL2 still requires external ensemble masks, crop caches and separately frozen full-view tokens",
               "full_objective_met": False, "test_sha256": file_sha256(selected_test),
               "canonical_cohort": dict(canonical.attrs) if canonical is not None else None,
               "source_snapshot": sources,
               "label_file_sha256": file_sha256(args.labels), "git_commit": git_revision(Path(__file__).resolve().parents[2]),
               "elapsed_seconds": time.time() - t0}
    if args.wandb:
        import wandb
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step3-seg-aware", job_type="eval",
                         name=f"patient-eval-{selected.name}", config={"selected_run": str(selected), "selection": "validation only",
                         "bootstrap_replicates": args.bootstrap, "bootstrap_unit": "patient", "git_commit": summary["git_commit"]})
        run.config.update({"canonical_cohort": summary["canonical_cohort"]})
        run.log({"evaluation/per_segment": wandb.Table(dataframe=metrics), "evaluation/selection": wandb.Table(dataframe=selection),
                 "evaluation/scatter": wandb.Image(str(args.out / "distal_scatter.png")),
                 "evaluation/metrics": wandb.Image(str(args.out / "per_segment.png"))})
        for row in metrics.itertuples():
            run.summary[f"test/r_{row.segment}"] = row.pearson_r
        if paired:
            run.summary.update({"paired/macro_auroc": paired["macro_auroc_model"], "paired/difference": paired["difference"],
                                "paired/difference_ci": paired["difference_ci"]})
        summary["wandb_url"] = run.url
        run.finish()
    write_json_atomic(args.out / "summary.json", summary)
    print(metrics[["segment", "n_studies", "pearson_r", "pearson_r_lo", "pearson_r_hi", "pearson_r_stenosis_present", "auroc"]].to_string(index=False))
    print(f"Selected {selected}; four distal targets: {distal_gate}; full objective: False", flush=True)


if __name__ == "__main__":
    main()
