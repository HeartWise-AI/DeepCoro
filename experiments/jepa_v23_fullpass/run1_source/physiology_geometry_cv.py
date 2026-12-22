"""Patient-grouped nested CV of one image-token + centreline physiology head.

All preprocessing, regularisation and feature-family selection are fitted inside
the outer training fold. Five outer folds provide honest head-level OOF scores.
Frozen upstream encoders/masks are reused and their lineage is explicitly logged;
this is not end-to-end cross-validation and not deployment-eligible by itself.
The fixed test split is read for scoring only after the development selection
manifest has been written. No test metric chooses a configuration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20261029
CS = (0.001, 0.01, 0.1, 1.0)
ALPHAS = (10.0, 100.0, 1000.0)
MODES = ("tokens_only", "geometry_only", "tokens_geometry")
N_PC = 64


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def commit(repo):
    result = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def load_images(files, wanted):
    features = {}
    for filename in files:
        with np.load(filename) as z:
            uids = z["uids"].astype(str)
            keep = np.array([u in wanted for u in uids])
            if not keep.any():
                continue
            p, mass, glob = z["P"][keep], z["M"][keep], z["G"][keep]
            # Same image-token families as Run 7; no report stenosis input.
            x = np.concatenate([p[:, [5, 6, 7, 8, 9]].reshape(keep.sum(), -1), glob,
                                np.log1p(mass[:, [5, 6, 7, 8, 9]])], axis=1).astype(np.float32)
            features.update(zip(uids[keep], x))
    return features


def quality_geometry(out):
    """Target-blind filtering of short/truncated catheter-like centreline paths."""
    from measurements_centreline import FEATURES, plot_examples
    frames = pd.read_parquet(out / "centreline_frames.parquet")
    coverage = frames[["prox_fraction", "mid_fraction", "dist_fraction"]].gt(.10).sum(axis=1)
    keep = frames.length_norm.ge(.15) & coverage.ge(2)
    accepted = frames.loc[keep].copy()
    table = accepted.groupby("StudyInstanceUID")[FEATURES].agg(["median", lambda x: x.quantile(.90)])
    table.columns = [f"{k}_{'p90' if str(a).startswith('<lambda') else a}" for k, a in table.columns]
    table["n_measured_videos"] = accepted.groupby("StudyInstanceUID").FileName.nunique()
    table["n_measured_frames"] = accepted.groupby("StudyInstanceUID").size()
    table.to_parquet(out / "centreline_study_quality.parquet")
    qc = dict(rule="length_norm >= .15 and >=2 LAD segment classes each cover >10% of path",
              uses_physiology_labels=False, uses_test_metrics=False,
              input_profiles=len(frames), accepted_profiles=int(keep.sum()),
              input_studies=int(frames.StudyInstanceUID.nunique()), accepted_studies=len(table),
              rejected_short_or_single_segment_profiles=int((~keep).sum()))
    (out / "centreline_quality_summary.json").write_text(json.dumps(qc, indent=2) + "\n")
    qc_dir = out / "quality_examples"; qc_dir.mkdir(exist_ok=True)
    plot_examples(accepted, pd.read_parquet(out / "strict_labels.parquet"), qc_dir)
    print("Target-blind centreline QC", qc, flush=True)
    return table


def preprocessing(n_image, n_geometry):
    return ColumnTransformer([
        ("image", make_pipeline(StandardScaler(), PCA(N_PC, svd_solver="randomized", iterated_power=3, random_state=SEED), StandardScaler()), list(range(n_image))),
        ("geometry", make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler()), list(range(n_image, n_image + n_geometry))),
        ("modality", "passthrough", [n_image + n_geometry]),
    ])


def select_columns(n_columns, mode):
    if mode == "tokens_only":
        return list(range(N_PC)) + [n_columns - 1]
    if mode == "geometry_only":
        return list(range(N_PC, n_columns))
    return list(range(n_columns))


def classifier(c):
    return LogisticRegression(C=c, max_iter=2500, class_weight="balanced", random_state=SEED)


def auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan


def cluster_ci(y, p, patients, repeats=1000, comparator=None):
    patients = np.asarray(patients); unique = np.unique(patients)
    indices = {u: np.flatnonzero(patients == u) for u in unique}
    rng = np.random.default_rng(SEED); values = []
    for _ in range(repeats):
        idx = np.concatenate([indices[u] for u in rng.choice(unique, len(unique), replace=True)])
        if len(np.unique(y[idx])) < 2:
            continue
        value = auc(y[idx], p[idx])
        if comparator is not None:
            value -= auc(y[idx], comparator[idx])
        values.append(value)
    return [float(x) for x in np.percentile(values, [2.5, 97.5])]


def inner_search(X, lab, n_image, n_geometry, n_splits, seed):
    y = lab.abnormal.to_numpy(); values = lab.value.to_numpy()
    target = np.where(lab.kind.eq("FFR"), .80, .89) - values
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(cv.split(X, y, lab.patient_id_anon))
    preds = {(mode, c): np.zeros(len(lab)) for mode in MODES for c in CS}
    regression = {alpha: np.zeros(len(lab)) for alpha in ALPHAS}
    for train, valid in folds:
        assert not set(lab.patient_id_anon.iloc[train]) & set(lab.patient_id_anon.iloc[valid])
        prep = preprocessing(n_image, n_geometry)
        za = prep.fit_transform(X[train]); zb = prep.transform(X[valid])
        for mode in MODES:
            cols = select_columns(za.shape[1], mode)
            for c in CS:
                model = classifier(c).fit(za[:, cols], y[train])
                preds[mode, c][valid] = model.predict_proba(zb[:, cols])[:, 1]
        for alpha in ALPHAS:
            model = Ridge(alpha=alpha).fit(za, target[train])
            regression[alpha][valid] = model.predict(zb)
    scores = {key: auc(y, p) for key, p in preds.items()}
    per_mode = {mode: max(((scores[mode, c], c) for c in CS), key=lambda x: x[0]) for mode in MODES}
    selected = max(((scores[mode, c], mode, c) for mode in ("tokens_only", "tokens_geometry") for c in CS), key=lambda x: x[0])
    best_alpha = min(ALPHAS, key=lambda alpha: mean_squared_error(target, regression[alpha]))
    records = [dict(mode=mode, C=c, auroc=score) for (mode, c), score in scores.items()]
    return per_mode, selected, best_alpha, records


def evaluate_rows(rows, prediction_columns, split):
    records = []
    for model, column in prediction_columns.items():
        for subset_name, mask in (("all", np.ones(len(rows), bool)), ("FFR", rows.kind.eq("FFR").to_numpy()),
                                  ("iFR", rows.kind.eq("iFR").to_numpy()), ("no_lad_pci", rows.pci_done_lad.eq(0).to_numpy())):
            sub = rows.loc[mask]; y = sub.abnormal.to_numpy(); p = sub[column].to_numpy()
            if len(np.unique(y)) < 2:
                continue
            lo, hi = cluster_ci(y, p, sub.patient_id_anon.to_numpy())
            records.append(dict(split=split, model=model, subset=subset_name, n_rows=len(sub),
                                n_patients=sub.patient_id_anon.nunique(), auroc=auc(y, p), ci_low=lo, ci_high=hi))
    return records


def plot_results(train, test, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5))
    for ax, rows, title, cols in (
        (axes[0], train, "Nested 5-fold patient OOF (development)", ("tokens_only", "geometry_only", "selected")),
        (axes[1], test, "Fixed test, selected on development only", ("tokens_only", "geometry_only", "selected")),
    ):
        if rows is None:
            ax.set_axis_off(); continue
        y = rows.abnormal.to_numpy()
        for column in cols:
            p = rows[column].to_numpy(); fpr, tpr, _ = roc_curve(y, p)
            lo, hi = cluster_ci(y, p, rows.patient_id_anon.to_numpy())
            ax.plot(fpr, tpr, label=f"{column}: {auc(y,p):.3f} ({lo:.2f}–{hi:.2f})")
        ax.plot([0, 1], [0, 1], color="grey", lw=.7); ax.legend(loc="lower right", fontsize=7)
        ax.set(xlabel="1 − specificity", ylabel="Sensitivity", title=f"{title}\nn={len(rows)}, known patient IDs only")
    fig.suptitle("Image-only LAD physiology: centreline geometry experiment (head-level CV)")
    fig.tight_layout(); fig.savefig(out / "physiology_roc.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    rows = train if test is None else test
    for ax, kind in zip(axes, ("FFR", "iFR")):
        sub = rows[rows.kind.eq(kind)]
        r = pearsonr(sub.value, sub.predicted_value).statistic
        mae = mean_absolute_error(sub.value, sub.predicted_value)
        ax.scatter(sub.value, sub.predicted_value, s=12, alpha=.45)
        ax.plot([.3, 1.05], [.3, 1.05], color="grey", lw=.7)
        ax.set(xlabel=f"Measured {kind}", ylabel=f"Predicted {kind}", title=f"Continuous ridge, {kind}: r={r:.3f}, MAE={mae:.3f}")
    fig.suptitle("Continuous pressure regression (separate prespecified single-head comparison)")
    fig.tight_layout(); fig.savefig(out / "continuous_scatter.png", dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="physiology_geometry_v1")
    ap.add_argument("--caches", nargs="+", default=["cache_pilot.npz", "cache_phys.npz", "cache_val.npz", "cache_test.npz"])
    ap.add_argument("--evaluate-test", action="store_true")
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args(); out = Path(args.cohort); start = time.time()
    if (out / "test_predictions.parquet").exists():
        raise RuntimeError("Test was already evaluated for this run. Create a new prespecified run for any further experiment.")
    labels = pd.read_parquet(out / "strict_labels.parquet")
    image = load_images(args.caches, set(labels.StudyInstanceUID))
    geometry = quality_geometry(out)
    # These cached-map fields are useful for QC, but require separate external
    # stenosis/ensemble models. The centreline experiment uses only properties
    # reproducible from one integrated model's class mask.
    geometry = geometry.loc[:, ~geometry.columns.str.startswith(("sten_channel_", "agreement_"))]
    labels = labels[labels.StudyInstanceUID.isin(image)].reset_index(drop=True)
    ni = len(next(iter(image.values()))); ng = len(geometry.columns)
    image_matrix = np.stack([image[u] for u in labels.StudyInstanceUID])
    geom_matrix = geometry.reindex(labels.StudyInstanceUID).to_numpy(dtype=np.float32)
    x = np.c_[image_matrix, geom_matrix, labels.kind.eq("FFR").to_numpy(dtype=np.float32)]
    development = labels.Split.ne("test").to_numpy(); tr = labels[development].reset_index(drop=True); te = labels[~development].reset_index(drop=True)
    xtr, xte = x[development], x[~development]
    assert not set(tr.patient_id_anon) & set(te.patient_id_anon)
    assert not tr.patient_id_anon.astype(str).str.strip().eq("").any()
    audit = json.loads((out / "audit.json").read_text())
    config = dict(seed=SEED, n_outer_folds=5, n_inner_folds=4, pca=N_PC, C_grid=CS, ridge_alpha_grid=ALPHAS,
                  feature_modes=MODES, primary_selection_modes=["tokens_only", "tokens_geometry"],
                  excluded_geometry_inputs=["external stenosis channel", "ensemble agreement"],
                  n_development_rows=len(tr), n_test_rows=len(te), n_image_features=ni, n_geometry_features=ng,
                  test_development_patient_overlap=0, report_stenosis_input=False, labels_sha256=sha256(out / "strict_labels.parquet"),
                  geometry_sha256=sha256(out / "centreline_study_quality.parquet"), code_sha256=sha256(__file__),
                  geometry_quality_rule="length_norm >= .15; at least2 LAD classes each cover >10% of centreline",
                  git_deepcoro=commit(Path(__file__).resolve().parents[2]), git_echojepa=commit("/volume/EchoJEPA"),
                  git_clip=commit("/volume/DeepCORO_CLIP"),
                  inference_lineage="one fitted physiology head over frozen EchoJEPA tokens and cached external-ensemble mask geometry",
                  deployment_eligible=False, fully_patient_disjoint_end_to_end_cv=False,
                  upstream_cv_limitation="Head folds are patient-disjoint; frozen encoder was previously trained on stenosis data including supplied train patients. Encoder is not refit per physiology fold.",
                  pressure_timing_verified=False, pressure_timing_limitation=audit["pressure_timing_limitation"])
    config.update(canonical_identity_verified=audit.get("canonical_identity_verified",False),
                  approved_evaluation_cohort=audit.get("approved_evaluation_cohort",False),
                  identity_manifest_sha256=audit.get("identity_manifest_sha256"),
                  ssl_exposure_audit_complete=audit.get("ssl_exposure_audit_complete",False),
                  residual_exposure_uncertainty=audit.get("residual_exposure_uncertainty"),
                  identity_scope=audit.get("identity_scope","historical supplied anonymous IDs only"))
    (out / "experiment_config.json").write_text(json.dumps(config, indent=2) + "\n")
    run = None
    if args.wandb:
        import wandb
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step5-physiology",
                         name="physiology-centreline-canonical-nestedcv-v1" if audit.get("canonical_identity_verified") else "physiology-centreline-nestedcv-v1", config=config, dir=str(out))
        (out / "wandb_url.txt").write_text(run.url + "\n")
    print(f"Development {len(tr)} rows/{tr.patient_id_anon.nunique()} patients; fixed test {len(te)} rows. image={ni}, geometry={ng}", flush=True)
    y = tr.abnormal.to_numpy(); outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = {mode: np.zeros(len(tr)) for mode in MODES}; oof["selected"] = np.zeros(len(tr)); ridge_oof = np.zeros(len(tr))
    tr["outer_fold"] = -1; all_search, choices = [], []
    for fold, (a, b) in enumerate(outer.split(xtr, y, tr.patient_id_anon)):
        assert not set(tr.patient_id_anon.iloc[a]) & set(tr.patient_id_anon.iloc[b])
        best, selected, alpha, search = inner_search(xtr[a], tr.iloc[a].reset_index(drop=True), ni, ng, 4, SEED + fold + 1)
        prep = preprocessing(ni, ng); za = prep.fit_transform(xtr[a]); zb = prep.transform(xtr[b])
        for mode in MODES:
            cols = select_columns(za.shape[1], mode); c = best[mode][1]
            oof[mode][b] = classifier(c).fit(za[:, cols], y[a]).predict_proba(zb[:, cols])[:, 1]
        oof["selected"][b] = oof[selected[1]][b]
        deficit = np.where(tr.kind.iloc[a].eq("FFR"), .80, .89) - tr.value.iloc[a].to_numpy()
        ridge_oof[b] = Ridge(alpha=alpha).fit(za, deficit).predict(zb)
        tr.loc[b, "outer_fold"] = fold
        choice = dict(fold=fold, train_rows=len(a), validation_rows=len(b), selected_mode=selected[1], selected_C=selected[2],
                      selected_inner_auc=selected[0], outer_auc=auc(y[b], oof["selected"][b]), ridge_alpha=alpha)
        choices.append(choice); all_search.extend(dict(outer_fold=fold, **r) for r in search)
        print(f"Fold {fold}: {choice}; elapsed={time.time()-start:.1f}s", flush=True)
        if run:
            run.log({"outer_fold": fold, "outer_auc": choice["outer_auc"], "elapsed_seconds": time.time()-start})
    for mode, prediction in oof.items():
        tr[mode] = prediction
    tr["continuous_deficit"] = ridge_oof
    tr["predicted_value"] = np.where(tr.kind.eq("FFR"), .80, .89) - ridge_oof
    assert tr.groupby("patient_id_anon").outer_fold.nunique().max() == 1
    tr.to_parquet(out / "train_oof.parquet", index=False)
    pd.DataFrame(choices).to_csv(out / "outer_fold_choices.csv", index=False)
    pd.DataFrame(all_search).to_csv(out / "inner_search.csv", index=False)
    rows = evaluate_rows(tr, {**{m:m for m in MODES}, "nested_selected":"selected", "continuous_ridge":"continuous_deficit"}, "nested_oof")
    delta = dict(value=auc(y, tr.selected) - auc(y, tr.tokens_only),
                 ci=cluster_ci(y, tr.selected.to_numpy(), tr.patient_id_anon.to_numpy(), comparator=tr.tokens_only.to_numpy()))
    print("Nested selected vs tokens-only delta", delta, flush=True)
    # Freeze the final configuration before accessing any test targets or metrics.
    best, selected, alpha, final_search = inner_search(xtr, tr, ni, ng, 5, SEED + 100)
    manifest = dict(selected_mode=selected[1], selected_C=selected[2], selected_development_cv_auc=selected[0],
                    baseline_modes={m:dict(C=best[m][1], development_cv_auc=best[m][0]) for m in MODES},
                    ridge_alpha=alpha, test_used_for_selection=False, selection_finished_unix=time.time(),
                    honest_nested_oof_auc=auc(y, tr.selected), selected_minus_tokens_nested=delta)
    (out / "selection_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    pd.DataFrame(final_search).to_csv(out / "final_development_search.csv", index=False)
    prep = preprocessing(ni, ng); za = prep.fit_transform(xtr); final = {}
    for mode in MODES:
        cols = select_columns(za.shape[1], mode)
        final[mode] = dict(columns=cols, estimator=classifier(best[mode][1]).fit(za[:, cols], y))
    deficit = np.where(tr.kind.eq("FFR"), .80, .89) - tr.value.to_numpy()
    ridge = Ridge(alpha=alpha).fit(za, deficit)
    joblib.dump(dict(preprocessing=prep, heads=final, selected_mode=selected[1], ridge=ridge,
                     geometry_columns=list(geometry.columns), config=config), out / "single_head_models.joblib")
    if args.evaluate_test:
        zb = prep.transform(xte)
        for mode, model in final.items():
            te[mode] = model["estimator"].predict_proba(zb[:, model["columns"]])[:, 1]
        te["selected"] = te[selected[1]]; te["continuous_deficit"] = ridge.predict(zb)
        te["predicted_value"] = np.where(te.kind.eq("FFR"), .80, .89) - te.continuous_deficit
        te.to_parquet(out / "test_predictions.parquet", index=False)
        rows += evaluate_rows(te, {**{m:m for m in MODES}, "development_selected":"selected", "continuous_ridge":"continuous_deficit"}, "test")
    result = pd.DataFrame(rows); result.to_csv(out / "metrics.csv", index=False)
    print(result.round(4).to_string(index=False), flush=True)
    plot_results(tr, te if args.evaluate_test else None, out)
    summary = dict(nested_oof_auc=auc(y, tr.selected), nested_delta_vs_tokens=delta["value"],
                   nested_delta_ci_low=delta["ci"][0], nested_delta_ci_high=delta["ci"][1],
                   selected_mode=selected[1], selected_C=selected[2], elapsed_seconds=time.time()-start,
                   deployment_eligible=False, physiology_gate_met=False)
    if args.evaluate_test:
        summary["test_auroc"] = auc(te.abnormal, te.selected)
    (out / "result_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if run:
        import wandb
        run.log({"roc":wandb.Image(str(out / "physiology_roc.png")), "continuous_scatter":wandb.Image(str(out / "continuous_scatter.png")),
                 "centreline_profiles":wandb.Image(str(out / "quality_examples" / "centreline_profiles.png")), "results":wandb.Table(dataframe=result),
                 "outer_fold_choices":wandb.Table(dataframe=pd.DataFrame(choices))})
        run.summary.update(summary); print(run.url, flush=True); run.finish()


if __name__ == "__main__":
    main()
