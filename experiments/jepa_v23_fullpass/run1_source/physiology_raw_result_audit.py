"""Audit dual endpoint emission and a training-only modality-prior reference.

Postprocessing only: no model, calibration, threshold, eligibility or selection
criterion changes. The prior uses endpoint prevalence among TRAINING labels.
The recorded endpoint selects a score only after both outputs are emitted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from physiology_geometry_cv import cluster_ci


def patient_roc_band(table, repeats=1000):
    patient = table.patient_id_anon.to_numpy()
    groups = np.unique(patient)
    positions = {g: np.flatnonzero(patient == g) for g in groups}
    y, score = table.abnormal.to_numpy(), table.pred.to_numpy()
    rng = np.random.default_rng(20261029)
    grid, curves = np.linspace(0, 1, 101), []
    for _ in range(repeats):
        idx = np.concatenate([positions[g] for g in rng.choice(groups, len(groups), replace=True)])
        if len(np.unique(y[idx])) < 2:
            continue
        x, tpr, _ = roc_curve(y[idx], score[idx])
        curves.append(np.interp(grid, x, tpr))
    bounds = np.percentile(np.asarray(curves), [2.5, 97.5], axis=0)
    return grid, bounds, len(curves)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evaluation", required=True)
    p.add_argument("--prefix", default="raw_val")
    p.add_argument("--cohort", default="physiology_canonical_geometry_v1")
    p.add_argument("--training", default="physiology_integrated_canonical_mixed_v1")
    p.add_argument("--train-study-manifest", help="For strict folds, exact fold-train rows rather than original-train pool")
    p.add_argument("--wandb", action="store_true")
    a = p.parse_args()
    folder, cohort = Path(a.evaluation), Path(a.cohort)
    (folder / "physiology_result_audit_source.py").write_bytes(Path(__file__).read_bytes())
    assert (folder / f"{a.prefix}_complete.json").exists()
    predictions = pd.read_parquet(folder / f"{a.prefix}_pressure_predictions.parquet")
    studies = pd.read_parquet(folder / f"{a.prefix}_study_predictions.parquet")
    assert studies.uid.is_unique and set(studies.uid) == set(predictions.StudyInstanceUID)
    assert np.isfinite(studies[["ffr", "ifr", "ffr_probability", "ifr_probability"]].to_numpy()).all()
    matched = predictions.StudyInstanceUID.map(studies.set_index("uid").ffr_probability)
    matched = np.where(predictions.kind.eq("FFR"), matched,
                       predictions.StudyInstanceUID.map(studies.set_index("uid").ifr_probability))
    assert np.allclose(matched, predictions.pred, atol=1e-7, rtol=0)
    labels = pd.read_parquet(cohort / "strict_labels.parquet")
    train_rows = (pd.read_parquet(a.train_study_manifest) if a.train_study_manifest else
                  pd.read_parquet(cohort / "raw_study_rows.parquet").query("Split == 'train'"))
    train_manifest = json.loads((Path(a.training) / "manifest.json").read_text())
    assert hashlib.sha256("\n".join(train_rows.uid).encode()).hexdigest() == train_manifest["train_uids_sha256"]
    training = labels[labels.StudyInstanceUID.isin(train_rows.uid)]
    assert len(training) == train_manifest["train_pressure_rows"]
    priors = training.groupby("kind").abnormal.mean().to_dict()
    predictions["training_modality_prior"] = predictions.kind.map(priors)
    rows = []
    for subset, mask in (("all", np.ones(len(predictions), dtype=bool)), ("FFR", predictions.kind.eq("FFR")),
                         ("iFR", predictions.kind.eq("iFR"))):
        q = predictions.loc[mask]
        y, score, prior, patients = q.abnormal.to_numpy(), q.pred.to_numpy(), q.training_modality_prior.to_numpy(), q.patient_id_anon.to_numpy()
        if len(np.unique(y)) != 2:
            continue
        lo, hi = cluster_ci(y, score, patients, comparator=prior)
        rows.append(dict(subset=subset, measurements=len(q), patients=q.patient_id_anon.nunique(),
                         model_auroc=float(roc_auc_score(y, score)), modality_prior_auroc=float(roc_auc_score(y, prior)),
                         model_minus_prior=float(roc_auc_score(y, score)-roc_auc_score(y, prior)),
                         paired_patient_bootstrap_delta_low=lo, paired_patient_bootstrap_delta_high=hi))
    table = pd.DataFrame(rows)
    table.to_csv(folder / f"{a.prefix}_modality_prior_comparison.csv", index=False)
    audit = dict(dual_endpoint_studies=len(studies), observed_modality_needed_at_inference=False,
                 both_ffr_and_ifr_emitted_per_study=True, emitted_scores_reproduce_scoring=True,
                 prior_fitted_on_training_only=True, training_endpoint_priors=priors,
                 eligibility_changed=False, model_or_threshold_changed=False, test_used_for_selection=False,
                 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (folder / f"{a.prefix}_dual_endpoint_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, column in (("Integrated image model", "pred"), ("Training endpoint-prior reference", "training_modality_prior")):
        x, y, _ = roc_curve(predictions.abnormal, predictions[column])
        ax.plot(x, y, label=f"{name}: {roc_auc_score(predictions.abnormal, predictions[column]):.3f}")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Raw validation; both endpoints emitted per study")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / f"{a.prefix}_modality_prior_roc.png", dpi=150)
    plt.close(fig)
    metrics = pd.read_csv(folder / f"{a.prefix}_metrics.csv").set_index("subset")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, kind in zip(axes, ("all", "FFR", "iFR")):
        q = predictions if kind == "all" else predictions[predictions.kind.eq(kind)]
        x, y, _ = roc_curve(q.abnormal, q.pred)
        grid, band, valid = patient_roc_band(q)
        result = metrics.loc[kind]
        label = f"AUC {result.auroc:.3f} (95% CI {result.ci_low:.3f}–{result.ci_high:.3f})"
        ax.plot(x, y, label=label, color="#20639b")
        ax.fill_between(grid, band[0], band[1], alpha=.16, color="#20639b")
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=.7)
        ax.set(title=f"{kind}: {len(q)} measurements / {q.patient_id_anon.nunique()} patients",
               xlabel="False positive rate", ylabel="True positive rate")
        ax.legend(fontsize=8, loc="lower right")
        ax.text(.02, .97, f"{valid} valid patient bootstrap samples", transform=ax.transAxes, va="top", fontsize=8)
    fig.suptitle("Raw validation: fixed model; pointwise 95% patient-bootstrap ROC bands")
    fig.tight_layout()
    fig.savefig(folder / f"{a.prefix}_roc_cis.png", dpi=150)
    plt.close(fig)
    if a.wandb:
        import wandb
        url = (folder / "wandb_url.txt").read_text().strip()
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", id=url.rsplit("/", 1)[-1], resume="must")
        run.log({"raw_val/modality_prior_comparison": wandb.Table(dataframe=table),
                 "raw_val/prior_roc": wandb.Image(str(folder / f"{a.prefix}_modality_prior_roc.png")),
                 "raw_val/roc_with_cis": wandb.Image(str(folder / f"{a.prefix}_roc_cis.png"))})
        run.summary.update(audit)
        artifact = wandb.Artifact(folder.parent.name + "-" + folder.name + "-endpoint-audit", type="audit")
        for path in (folder / "physiology_result_audit_source.py", folder / f"{a.prefix}_dual_endpoint_audit.json",
                     folder / f"{a.prefix}_modality_prior_comparison.csv"):
            artifact.add_file(str(path))
        run.log_artifact(artifact)
        run.finish()
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
