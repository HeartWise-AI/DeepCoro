"""Emit both pressure endpoints from image features, without observed kind input.

This packages an already selected, frozen physiology_geometry_cv.py classifier.
Two fixed task queries produce FFR and iFR probabilities for EVERY study. The
observed measurement kind is used only to select the matching target in scoring.
No configuration or coefficient is selected using test results. Outer-fold heads
are reproduced from saved training choices solely to emit the unobserved endpoint
and add a non-image modality-prior comparison. Reproduction is numerically checked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_curve

from physiology_geometry_cv import (auc, classifier, cluster_ci, evaluate_rows, load_images,
                                    preprocessing, select_columns)


def fixed_query_probabilities(estimator, transformed, columns):
    n = len(transformed)
    both = np.concatenate((transformed.copy(), transformed.copy()))
    both[:n, -1] = 1.0  # Fixed FFR output query.
    both[n:, -1] = 0.0  # Fixed iFR output query.
    probability = estimator.predict_proba(both[:, columns])[:, 1]
    return probability[:n], probability[n:]


class DualEndpointClassifier:
    """One fitted image classifier with two fixed endpoint output queries.

    predict_endpoints accepts image features (and geometry when selected), never
    an observed modality or clinical covariate. Images/geometry are processed
    once; both task outputs use the same fitted head and coefficients.
    """
    def __init__(self, preprocess, estimator, columns, image_dim, geometry_dim, selected_mode):
        self.preprocess = preprocess
        self.estimator = estimator
        self.columns = columns
        self.image_dim = image_dim
        self.geometry_dim = geometry_dim
        self.selected_mode = selected_mode

    def predict_endpoints(self, image_geometry):
        x = np.asarray(image_geometry, dtype=np.float32)
        if x.ndim != 2:
            raise ValueError("image features must be a two-dimensional study matrix")
        if x.shape[1] == self.image_dim and self.selected_mode == "tokens_only":
            x = np.c_[x, np.full((len(x), self.geometry_dim), np.nan)]
        if x.shape[1] != self.image_dim + self.geometry_dim:
            raise ValueError("expected image/geometry features only; measured modality is not an inference input")
        transformed = self.preprocess.transform(np.c_[x, np.zeros(len(x))])
        ffr, ifr = fixed_query_probabilities(self.estimator, transformed, self.columns)
        return pd.DataFrame(dict(ffr_abnormal_probability=ffr, ifr_abnormal_probability=ifr))


def select_observed(ffr, ifr, rows):
    # Selection is an evaluation operation, after both outputs already exist.
    return np.where(rows.kind.eq("FFR"), ffr, ifr)


def plot_endpoint_rocs(train, test, out):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.5))
    for row_axes, rows, split in ((axes[0], train, "Nested patient OOF"), (axes[1], test, "Fixed test")):
        for ax, kind in zip(row_axes, ("all", "FFR", "iFR")):
            sub = rows if kind == "all" else rows[rows.kind.eq(kind)]
            y = sub.abnormal.to_numpy()
            for column, name in (("selected", "Development-selected image head"),
                                 ("modality_prior", "Training-only modality prior")):
                p = sub[column].to_numpy(); fpr, tpr, _ = roc_curve(y, p)
                lo, hi = cluster_ci(y, p, sub.patient_id_anon.to_numpy())
                ax.plot(fpr, tpr, label=f"{name}\nAUC {auc(y,p):.3f} ({lo:.2f}–{hi:.2f})")
            ax.plot([0, 1], [0, 1], color="grey", lw=.7)
            ax.set(title=f"{split}: {kind}, n={len(sub)}", xlabel="1 − specificity", ylabel="Sensitivity")
            ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("Both FFR/iFR outputs emitted for every study; observed kind only selects the scored endpoint")
    fig.tight_layout(rect=(0, 0, 1, .96)); fig.savefig(out / "endpoint_roc_with_modality_prior.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="physiology_geometry_v1")
    ap.add_argument("--caches", nargs="+", default=["cache_pilot.npz", "cache_phys.npz", "cache_val.npz", "cache_test.npz"])
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args(); out = Path(args.cohort)
    manifest_before = hashlib.sha256((out / "selection_manifest.json").read_bytes()).hexdigest()
    stored = joblib.load(out / "single_head_models.joblib")
    config = stored["config"]; ni, ng = config["n_image_features"], config["n_geometry_features"]
    tr = pd.read_parquet(out / "train_oof.parquet"); te = pd.read_parquet(out / "test_predictions.parquet")
    all_rows = pd.concat((tr, te), ignore_index=True)
    images = load_images(args.caches, set(all_rows.StudyInstanceUID))
    geom = pd.read_parquet(out / "centreline_study_quality.parquet")[stored["geometry_columns"]]
    def features(rows):
        return np.c_[np.stack([images[u] for u in rows.StudyInstanceUID]), geom.reindex(rows.StudyInstanceUID).to_numpy(dtype=np.float32)]
    xtr_image, xte_image = features(tr), features(te)
    xtr = np.c_[xtr_image, tr.kind.eq("FFR").to_numpy(dtype=np.float32)]
    xte = np.c_[xte_image, te.kind.eq("FFR").to_numpy(dtype=np.float32)]
    search = pd.read_csv(out / "inner_search.csv"); choices = pd.read_csv(out / "outer_fold_choices.csv").set_index("fold")
    max_error = 0.0
    for mode in (*stored["heads"], "selected"):
        tr[f"{mode}_ffr"] = np.nan; tr[f"{mode}_ifr"] = np.nan
    tr["modality_prior"] = np.nan
    for fold in sorted(tr.outer_fold.unique()):
        valid = np.flatnonzero(tr.outer_fold.eq(fold)); train = np.flatnonzero(tr.outer_fold.ne(fold))
        assert not set(tr.patient_id_anon.iloc[train]) & set(tr.patient_id_anon.iloc[valid])
        prep = preprocessing(ni, ng); za = prep.fit_transform(xtr[train]); zb = prep.transform(xtr[valid])
        for mode in stored["heads"]:
            options = search[search.outer_fold.eq(fold) & search["mode"].eq(mode)]
            c = float(options.sort_values("auroc", ascending=False, kind="stable").iloc[0].C)
            cols = select_columns(za.shape[1], mode)
            model = classifier(c).fit(za[:, cols], tr.abnormal.to_numpy()[train])
            ffr, ifr = fixed_query_probabilities(model, zb, cols)
            tr.loc[valid, f"{mode}_ffr"] = ffr; tr.loc[valid, f"{mode}_ifr"] = ifr
            reproduced = select_observed(ffr, ifr, tr.iloc[valid])
            max_error = max(max_error, float(np.max(np.abs(reproduced - tr[mode].to_numpy()[valid]))))
        mode = choices.at[fold, "selected_mode"]
        tr.loc[valid, "selected_ffr"] = tr.loc[valid, f"{mode}_ffr"]
        tr.loc[valid, "selected_ifr"] = tr.loc[valid, f"{mode}_ifr"]
        prior = tr.iloc[train].groupby("kind").abnormal.mean()
        tr.loc[valid, "modality_prior"] = tr.kind.iloc[valid].map(prior)
    assert max_error < 1e-6, f"saved OOF predictions were not exactly reproduced: {max_error}"
    transformed = stored["preprocessing"].transform(xte)
    for mode, model in stored["heads"].items():
        ffr, ifr = fixed_query_probabilities(model["estimator"], transformed, model["columns"])
        te[f"{mode}_ffr"] = ffr; te[f"{mode}_ifr"] = ifr
        max_error = max(max_error, float(np.max(np.abs(select_observed(ffr, ifr, te) - te[mode]))))
    selected_mode = stored["selected_mode"]
    te["selected_ffr"] = te[f"{selected_mode}_ffr"]; te["selected_ifr"] = te[f"{selected_mode}_ifr"]
    prior = tr.groupby("kind").abnormal.mean(); te["modality_prior"] = te.kind.map(prior)
    selected = stored["heads"][selected_mode]
    # A script's __main__ class cannot be imported by a later joblib.load.
    # Instantiate the named-module class so this artifact reloads independently.
    from physiology_endpoint_queries import DualEndpointClassifier as StableDualEndpointClassifier
    deployment = StableDualEndpointClassifier(stored["preprocessing"], selected["estimator"], selected["columns"], ni, ng, selected_mode)
    predicted = deployment.predict_endpoints(xte_image)
    assert np.max(np.abs(predicted.ffr_abnormal_probability.to_numpy() - te.selected_ffr.to_numpy())) < 1e-6
    assert np.max(np.abs(predicted.ifr_abnormal_probability.to_numpy() - te.selected_ifr.to_numpy())) < 1e-6
    if selected_mode == "tokens_only":
        # Geometry omission must be harmless for the selected token-only model.
        omitted = deployment.predict_endpoints(xte_image[:, :ni])
        assert np.max(np.abs(omitted.to_numpy() - predicted.to_numpy())) < 1e-6
    joblib.dump(deployment, out / "dual_endpoint_model.joblib")
    tr.to_parquet(out / "train_oof_both_endpoints.parquet", index=False)
    te.to_parquet(out / "test_both_endpoints.parquet", index=False)
    for split, rows in (("development", tr), ("test", te)):
        endpoint_columns = ["StudyInstanceUID", "selected_ffr", "selected_ifr"]
        # Repeated modality-label rows share the exact image vector; BLAS batch
        # placement may still change the last floating-point bit of a logit.
        spread=rows.groupby("StudyInstanceUID")[["selected_ffr", "selected_ifr"]].agg(lambda s: s.max()-s.min())
        assert spread.to_numpy().max()<1e-7
        rows[endpoint_columns].drop_duplicates("StudyInstanceUID").to_parquet(out / f"{split}_study_endpoints.parquet", index=False)
    metric_rows = evaluate_rows(tr, {"frozen_selected_image_head":"selected", "modality_only_prior":"modality_prior"}, "nested_oof")
    metric_rows += evaluate_rows(te, {"frozen_selected_image_head":"selected", "modality_only_prior":"modality_prior"}, "test")
    metrics = pd.DataFrame(metric_rows); metrics.to_csv(out / "endpoint_query_metrics.csv", index=False)
    plot_endpoint_rocs(tr, te, out)
    info = dict(observed_kind_required_at_inference=False, endpoints_emitted_for_every_study=["FFR", "iFR"],
                fixed_queries=dict(FFR=1, iFR=0), source_model_unchanged=True,
                configuration_reselected=False, new_test_tuning=False,
                original_prediction_max_absolute_error=max_error,
                selection_manifest_sha256=manifest_before,
                wrapper_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                selected_mode=selected_mode,
                modality_only_development_auc=auc(tr.abnormal, tr.modality_prior),
                modality_only_test_auc=auc(te.abnormal, te.modality_prior),
                image_development_auc=auc(tr.abnormal, tr.selected), image_test_auc=auc(te.abnormal, te.selected),
                deployment_eligible=False,
                deployment_limitation="The classifier API emits both endpoints without clinical inputs. Upstream image features still require external segmentation; integrated model must replace that source.")
    assert manifest_before == hashlib.sha256((out / "selection_manifest.json").read_bytes()).hexdigest()
    (out / "endpoint_emission_audit.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2), flush=True); print(metrics.round(4).to_string(index=False), flush=True)
    if args.wandb:
        import wandb
        run_id = (out / "wandb_url.txt").read_text().strip().rsplit("/", 1)[-1]
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", id=run_id, resume="must", dir=str(out))
        run.config.update({"observed_kind_required_at_inference":False, "output_endpoints":["FFR", "iFR"],
                           "task_query_interpretation":"Two fixed endpoint queries are always emitted; measured kind only selects the scored target."}, allow_val_change=True)
        run.log({"endpoint_roc_with_modality_prior":wandb.Image(str(out / "endpoint_roc_with_modality_prior.png")),
                 "endpoint_query_results":wandb.Table(dataframe=metrics)})
        run.summary.update(info); run.finish()


if __name__ == "__main__":
    main()
