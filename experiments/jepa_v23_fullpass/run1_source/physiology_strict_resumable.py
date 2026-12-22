"""Isolated strict fixed-SSL joint pressure/all18 control; never a warm-base run.

One shared integrated encoder predicts its own masks, scale-free centreline
measurements, study vectors and both pressure endpoints in at most two image
encoder calls at inference. Report severity is an optional TRAINING target,
never an input. ARCADE training labels retain mask anatomy while a final encoder
block is updated. Validation selects the checkpoint; fixed test scoring is a
separate command with a one-evaluation guard.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, roc_auc_score
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from integrated_cache import memory_limit
from integrated_data import CachedMasks, StudyClips, load_video_clip, one_study, sha256_file
from integrated_model import ALL_SEGMENTS, DISTAL_CLASSES, IntegratedStudyModel, load_encoder, segmentation_loss
from integrated_losses import study_supervision_loss
from integrated_study import amp, study_mask_image
from physiology_geometry_cv import cluster_ci
from physiology_head import PhysiologyHead, physiology_loss
from physiology_mask_geometry import GEOMETRY_DIM
from physiology_resume import Checkpoints, augmentation_rng, study_order


def prepare_studies(cohort):
    cohort = Path(cohort)
    labels = pd.read_parquet(cohort / "strict_labels.parquet")
    studies = labels.drop_duplicates("StudyInstanceUID")[["StudyInstanceUID", "patient_id_anon", "Split"]].copy()
    studies["uid"] = studies.StudyInstanceUID
    from fit_heads import labels as severity_labels
    stenosis = severity_labels(studies.uid)[[f"{g}_stenosis" for g in ALL_SEGMENTS]]
    studies = studies.join(stenosis, on="uid")
    assert studies.patient_id_anon.notna().all() and studies.patient_id_anon.astype(str).str.strip().ne("").all()
    patient_splits = studies.groupby("patient_id_anon").Split.nunique()
    assert patient_splits.max() == 1
    # Actual immutable readable raw bags are supplied by --split-dir for train
    # and by --evaluate-studies for evaluation. No learned input filter is read.
    return studies, labels


class PhysiologyClips(StudyClips):
    def __init__(self, rows, groups, max_views, training=False, seed=20261029, epoch=0):
        super().__init__(rows, groups, max_views)
        self.training = training
        self.seed, self.epoch = seed, epoch

    def __getitem__(self, i):
        row = self.rows.iloc[i]; files = sorted(row.files)
        if self.training:
            rng = augmentation_rng(self.seed, self.epoch, row.uid)
            files = [files[j] for j in rng.permutation(len(files))]
        files = files[:self.max_views]
        loaded = [load_video_clip(f, return_metadata=True) for f in files]
        clips = [item[0] for item in loaded]
        if self.training:
            clips = [(x * rng.uniform(.92, 1.08) + rng.uniform(-.025, .025)).clamp(0, 1) for x in clips]
        return dict(uid=row.uid, clips=clips, patient=str(row.patient_id_anon),
                    severity=torch.tensor([float(row[f"{g}_stenosis"]) / 100 for g in self.groups]),
                    video_provenance=[item[1] for item in loaded])


def load_integrated(checkpoint, device, train_blocks=0, reset_head=False, geometry_dim=38):
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = IntegratedStudyModel(load_encoder(None, "cpu"), bundle["groups"], train_blocks, bundle["decoder_width"])
    existing = bundle.get("physiology")
    if reset_head:
        if bundle["lineage"].get("fixed_ssl_source_sha256") != "a0303cae6e271363a3a57a6fd94f1b6d8a3c59a70f14fe7f9e71255e61ee6861":
            raise ValueError("Strict training requires verified fixed coronary SSL ep60 initialization")
        if not bundle["lineage"].get("fresh_study_task_heads") or bundle["lineage"].get("mil_init_sha256") is not None:
            raise ValueError("Strict training cannot reuse adapted study heads or supervised warm-start weights")
        if bundle["lineage"].get("physiology_warmstart_sha256") or bundle["lineage"].get("pressure_training_complete"):
            raise ValueError("Every strict fold must begin from the same unadapted fresh initial bundle")
        if bundle["lineage"].get("teacher_masks_used") is not False:
            raise ValueError("Strict initialization requires fresh ARCADE-only decoder; no MHI teacher")
    if existing:
        model.physiology_head = PhysiologyHead(**existing)
    model.load_state_dict(bundle["state_dict"], strict=True)
    indices = tuple(model.groups.index(g) for g in ("left_main", "prox_lad", "mid_lad", "dist_lad", "D1", "D2"))
    config = dict(feature_dim=len(indices) * model.enc.embed_dim, geometry_dim=geometry_dim, group_indices=indices)
    if reset_head or model.physiology_head is None:
        model.physiology_head = PhysiologyHead(**config)
    elif existing["geometry_dim"] != geometry_dim:
        raise ValueError("Evaluation geometry dimension disagrees with selected checkpoint")
    else:
        config = existing
    # Fit fresh severity heads, pooling and pressure head jointly. Preserve the
    # new ARCADE-only decoder while mask retention supervises trunk changes.
    for name, p in model.named_parameters():
        if name.startswith("physiology_head."):
            p.requires_grad_(reset_head)
        elif name.startswith("mask_decoder."):
            p.requires_grad_(False)
        elif name.startswith("head."):
            p.requires_grad_(reset_head)
        elif name.startswith("enc."):
            pass  # IntegratedStudyModel already selected the last blocks.
        else:
            p.requires_grad_(reset_head)
    if train_blocks:
        model.enc.use_activation_checkpointing = True
    return model.to(device), config, bundle


def forward(model, clips, args):
    calls = []
    hook = model.enc.register_forward_hook(lambda *_: calls.append(1))
    try:
        with amp(args.device):
            result = model(clips, full_res=args.full_res, crop_res=args.crop_res,
                           max_full_views=args.max_views, crops_per_group=args.crops_per_group)
    finally:
        hook.remove()
    if len(calls) > 2 or len(calls) != result["encoder_passes"]:
        raise RuntimeError("Strict study forward violated the measured shared-encoder pass budget")
    result["actual_study_encoder_calls"] = len(calls)
    return result


def gradient_health(model):
    families = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        family = ("encoder" if name.startswith("enc.") else
                  "pressure" if name.startswith("physiology_head.") else
                  "stenosis_"+model.groups[int(name.split(".")[1])] if name.startswith("head.") else "pooling")
        d = families.setdefault(family, dict(parameters=0, gradient_tensors=0, nonzero_gradient_tensors=0,
                                            all_gradients_finite=True, gradient_l2_squared=0.0))
        d["parameters"] += param.numel()
        if param.grad is not None:
            grad = param.grad.detach().float()
            d["gradient_tensors"] += 1
            d["all_gradients_finite"] &= bool(torch.isfinite(grad).all())
            magnitude = float(grad.square().sum())
            d["nonzero_gradient_tensors"] += int(magnitude > 0)
            d["gradient_l2_squared"] += magnitude
    if not all(x["all_gradients_finite"] for x in families.values()):
        raise RuntimeError("Nonfinite strict-control gradient")
    return families


def endpoint_rows(study_predictions, labels):
    merged = labels.merge(study_predictions, left_on="StudyInstanceUID", right_on="uid", how="inner", validate="many_to_one")
    merged["pred"] = np.where(merged.kind.eq("FFR"), merged.ffr_probability, merged.ifr_probability)
    merged["predicted_value"] = np.where(merged.kind.eq("FFR"), merged.ffr, merged.ifr)
    return merged


def write_inference_manifest(study_predictions,audit,args,out,prefix,checkpoint=None):
    """Wide all18 artifact and actual ordered-file provenance for paired gates."""
    prediction_path=out/f"{prefix}_wide_predictions.parquet"
    wide=study_predictions.rename(columns={"uid":"StudyInstanceUID"}).set_index("StudyInstanceUID")
    wide.to_parquet(prediction_path)
    input_protocol=json.loads(Path(args.input_protocol_manifest).read_text()) if args.input_protocol_manifest else {
        "protocol":"curated_training_reference",
        "source_filter":"diagnostic + coronary-view/contrast/no-stent classifier curation",
        "final_raw_input_protocol":False,
    }
    manifest=dict(state="complete" if checkpoint else "predictions_complete_checkpoint_pending",
                   input_protocol=input_protocol,
                   checkpoint_sha256=sha256_file(checkpoint) if checkpoint else None,
                   checkpoint_path=str(checkpoint) if checkpoint else None,
                   runtime=dict(predictions_sha256=sha256_file(prediction_path),prediction_path=str(prediction_path),
                                n_studies=len(wide),max_measured_encoder_passes=max(x["encoder_passes"] for x in audit),
                                sampling="uniform16 across each native video; source frame indices/FPS recorded; no FPS resampling"),
                   studies=[dict(StudyInstanceUID=x["uid"],FileNames=[v["FileName"] for v in x["video_provenance"]],
                                 encoder_passes=x["encoder_passes"],video_provenance=x["video_provenance"]) for x in audit],
                   pressure_endpoints=["FFR","iFR"],stenosis_segments=list(ALL_SEGMENTS),ensemble=False)
    (out/f"{prefix}_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return manifest


def physiology_metrics(rows, bootstrap=0):
    result = []
    for name, mask in (("all", np.ones(len(rows), bool)), ("FFR", rows.kind.eq("FFR").to_numpy()),
                       ("iFR", rows.kind.eq("iFR").to_numpy()), ("no_recorded_lad_pci", rows.pci_done_lad.eq(0).to_numpy())):
        sub = rows.loc[mask]
        if not len(sub):
            continue
        y, p = sub.abnormal.to_numpy(), sub.pred.to_numpy()
        auroc = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan
        r = float(np.corrcoef(sub.value, sub.predicted_value)[0, 1]) if sub.value.std() > 0 and sub.predicted_value.std() > 0 else np.nan
        row = dict(subset=name, n_rows=len(sub), n_patients=sub.patient_id_anon.nunique(), auroc=auroc,
                   continuous_r=r, continuous_mae=float(mean_absolute_error(sub.value, sub.predicted_value)))
        if bootstrap and np.isfinite(auroc):
            row["ci_low"], row["ci_high"] = cluster_ci(y, p, sub.patient_id_anon.to_numpy(), repeats=bootstrap)
        result.append(row)
    return pd.DataFrame(result)


@torch.inference_mode()
def predict(model, studies, labels, args, out, prefix):
    model.eval()
    dl = DataLoader(PhysiologyClips(studies, model.groups, args.max_views), batch_size=1,
                    num_workers=args.workers, collate_fn=one_study)
    predictions, audit = [], []
    for i, sample in enumerate(dl):
        calls = []; handle = model.enc.register_forward_hook(lambda *_: calls.append(1))
        start = time.monotonic()
        try:
            result = forward(model, sample["clips"], args)
        finally:
            handle.remove()
        assert len(calls) == result["encoder_passes"] and len(calls) <= 2
        p = result["physiology"]
        row = dict(uid=sample["uid"], ffr=float(p["ffr"][0]), ifr=float(p["ifr"][0]),
                   ffr_probability=float(p["ffr_logit"][0].sigmoid()), ifr_probability=float(p["ifr_logit"][0].sigmoid()))
        for group, severity, probability in zip(model.groups, result["severity"].float().cpu(), result["binary_probability"].float().cpu()):
            row[f"{group}_sev"] = float(severity); row[f"{group}_bin"] = float(probability)
        predictions.append(row)
        audit.append(dict(uid=sample["uid"], encoder_passes=len(calls), crop_count=len(result["crop_specs"]),
                          seconds=time.monotonic()-start, geometry_audit=result.get("geometry_audit"),
                          video_provenance=sample["video_provenance"]))
        if i == 0:
            study_mask_image(result, sample["clips"][0], out / f"{prefix}_masks.png")
        if (i + 1) % 25 == 0:
            print(f"{prefix} {i+1}/{len(studies)} studies, {np.mean([r['seconds'] for r in audit]):.3f}s/study", flush=True)
    pred = pd.DataFrame(predictions)
    if not np.isfinite(pred.drop(columns="uid").to_numpy(dtype=float)).all():
        raise RuntimeError("Strict model emitted nonfinite outputs; no cohort rows may be silently dropped")
    scored = endpoint_rows(pred, labels)
    pred.to_parquet(out / f"{prefix}_study_predictions.parquet", index=False)
    scored.to_parquet(out / f"{prefix}_pressure_predictions.parquet", index=False)
    (out / f"{prefix}_inference_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    write_inference_manifest(pred,audit,args,out,prefix,args.checkpoint if args.command=="evaluate" else None)
    return scored, audit


def save_bundle(model, path, cfg, source, args, normalization_info, **extra):
    cohort_audit=json.loads((Path(args.cohort)/"audit.json").read_text())
    lineage = {**source["lineage"], "physiology_warmstart_sha256":sha256_file(args.checkpoint),
               "physiology_labels_sha256":sha256_file(Path(args.cohort) / "strict_labels.parquet"),
               "physiology_training": "raw diagnostic clips; own masks and own centreline features; both continuous and binary outputs",
               "geometry_normalization":normalization_info,
               "pressure_timing_verified":False, "wire_position_verified":False,
               "pressure_training_complete":True,"strict_fold_joint_head_training":True,
               "canonical_identity_manifest_sha256":cohort_audit.get("identity_manifest_sha256"),
               "canonical_identity_verified":cohort_audit.get("canonical_identity_verified",False),
               "ssl_exposure_audit_complete":cohort_audit.get("ssl_exposure_audit_complete",False),
               "residual_exposure_uncertainty":cohort_audit.get("residual_exposure_uncertainty"),
               "validated":True, "validation_scope":"physiology selection cohort only; target gates unclaimed"}
    temporary = Path(str(path) + ".tmp")
    torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    groups=model.groups, decoder_width=model.mask_decoder.width, physiology=cfg,
                    lineage=lineage, args=vars(args), **extra), temporary)
    temporary.replace(path)


def plot_pressure(rows, out, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for kind in ("FFR", "iFR"):
        sub = rows[rows.kind.eq(kind)]
        if sub.abnormal.nunique() == 2:
            x, y, _ = roc_curve(sub.abnormal, sub.pred)
            axes[0].plot(x, y, label=f"{kind}: {roc_auc_score(sub.abnormal,sub.pred):.3f}")
    axes[0].plot([0,1],[0,1],color="grey",lw=.7); axes[0].legend(fontsize=8)
    axes[0].set(xlabel="1 − specificity", ylabel="Sensitivity", title=f"{prefix}: endpoint ROC")
    for ax, kind in zip(axes[1:], ("FFR", "iFR")):
        sub = rows[rows.kind.eq(kind)]
        ax.scatter(sub.value, sub.predicted_value, s=12, alpha=.5); ax.plot([.3,1.05],[.3,1.05],color="grey",lw=.7)
        ax.set(xlabel=f"Measured {kind}", ylabel=f"Predicted {kind}", title=f"{kind}, n={len(sub)}")
    fig.tight_layout(); fig.savefig(out / f"{prefix}_physiology.png", dpi=140); plt.close(fig)


def backward_study_batch(pending, threshold, stenosis_weight, accumulation_steps):
    """CCC across anatomical groups over up to two retained study graphs."""
    primary = torch.stack([p["loss"] for p in pending]).sum()
    target = torch.stack([p["target"] for p in pending])
    details = dict(ccc_valid_segments=0, ccc_loss=0.0, studies=len(pending))
    if stenosis_weight and torch.isfinite(target).any():
        retention, component = study_supervision_loss(
            torch.stack([p["severity"] for p in pending]), torch.stack([p["binary"] for p in pending]),
            target, threshold, mode="mae_ccc", ccc_weight=.1, binary_weight=.3,
        )
        primary = primary + stenosis_weight * len(pending) * retention
        details.update(component)
    (primary / accumulation_steps).backward()
    return details


def selected_studies(args, studies):
    if args.split_dir:
        root = Path(args.split_dir)
        return pd.read_parquet(root / "train_studies.parquet"), pd.read_parquet(root / "select_studies.parquet")
    raise ValueError("Strict training requires immutable explicit fold memberships and raw bags")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("smoke", "train", "evaluate"))
    p.add_argument("--checkpoint", required=True); p.add_argument("--out", required=True)
    p.add_argument("--cohort", default="physiology_geometry_v1"); p.add_argument("--split-dir")
    p.add_argument("--evaluate-studies"); p.add_argument("--evaluate-prefix", default="test")
    p.add_argument("--input-protocol-manifest", help="Frozen evaluation input provenance, independent of training curation")
    p.add_argument("--device", default="cuda:2"); p.add_argument("--memory-gb", type=float, default=8)
    p.add_argument("--train-blocks", type=int, default=1); p.add_argument("--geometry-dim", type=int, default=38)
    p.add_argument("--full-res", type=int, default=224); p.add_argument("--crop-res", type=int, default=224)
    p.add_argument("--max-views", type=int, default=12); p.add_argument("--crops-per-group", type=int, default=1)
    p.add_argument("--epochs", type=int, default=3); p.add_argument("--steps-per-epoch", type=int, default=0)
    p.add_argument("--train-limit", type=int, default=0); p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--geometry-calibration-studies", type=int, default=32)
    p.add_argument("--head-lr", type=float, default=1e-4); p.add_argument("--pool-lr", type=float, default=1e-5)
    p.add_argument("--stenosis-head-lr", type=float, default=1e-4)
    p.add_argument("--accumulation-steps", type=int, default=8)
    p.add_argument("--ccc-max-batch-views", type=int, default=12)
    p.add_argument("--encoder-lr", type=float, default=1e-6); p.add_argument("--stenosis-weight", type=float, default=.2)
    p.add_argument("--mask-manifest", default="integrated_arcade_v1/manifest.json")
    p.add_argument("--mask-weight", type=float, default=.2); p.add_argument("--mask-every", type=int, default=4)
    p.add_argument("--workers", type=int, default=2); p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261029); p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--gradient-audit", action="store_true")
    p.add_argument("--ordered-smoke", action="store_true", help="Engineering only: preserve representative shape order")
    p.add_argument("--resume-latest", action="store_true")
    p.add_argument("--checkpoint-every-updates", type=int, default=25)
    args = p.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if args.ordered_smoke and args.command != "smoke":
        raise ValueError("Ordered shape selection is reserved for the bounded engineering smoke")
    cohort_audit=json.loads((Path(args.cohort)/"audit.json").read_text())
    if args.command!="smoke" and not (cohort_audit.get("canonical_identity_verified") and cohort_audit.get("approved_evaluation_cohort")):
        raise ValueError("Real physiology training/evaluation requires the root-approved canonical identity and exposure cohort; timing smoke remains permitted")
    if args.command=="evaluate" and (not args.evaluate_studies or not args.input_protocol_manifest):
        raise ValueError("Evaluation requires explicit study inputs and a frozen input-protocol manifest; curated training inputs are not the final deployment protocol")
    source_hashes={}
    previous_sources=json.loads((out/"source_snapshot_hashes.json").read_text()) if (out/"source_snapshot_hashes.json").exists() else None
    for source_name in (Path(__file__).name,"physiology_resume.py","physiology_head.py","physiology_mask_geometry.py","measurements_centreline.py",
                        "integrated_model.py","integrated_losses.py","integrated_data.py"):
        src=Path(__file__).resolve().parent/source_name
        if previous_sources is not None and previous_sources.get(source_name)!=sha256_file(src):
            raise ValueError("Existing fold source bytes differ; preserve this run and create a new version")
        snapshot=out/f"physiology_source_{src.stem}.py";snapshot.write_bytes(src.read_bytes())
        source_hashes[source_name]=sha256_file(snapshot)
    (out/"source_snapshot_hashes.json").write_text(json.dumps(source_hashes,indent=2)+"\n")
    torch.set_num_threads(args.threads); torch.manual_seed(args.seed); np.random.seed(args.seed)
    memory_limit(args.device, args.memory_gb)
    studies, labels = prepare_studies(args.cohort)
    training = args.command != "evaluate"
    model, head_cfg, source = load_integrated(args.checkpoint, args.device, args.train_blocks if training else 0,
                                              reset_head=training, geometry_dim=args.geometry_dim)
    run = None
    if args.wandb:
        import wandb
        config = vars(args) | dict(checkpoint_sha256=sha256_file(args.checkpoint), geometry_inputs="own predicted masks only",
                                  observed_kind_required_at_inference=False, output_endpoints=["FFR","iFR"],
                                  git_deepcoro=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                                  code_sha256=sha256_file(__file__), parent_lineage=source["lineage"],
                                  source_snapshot_hashes=source_hashes,cohort_audit=cohort_audit,
                                  base_refit_per_fold=True,
                                  base_exposure_limitation="fixed SSL ancestor with24 unresolved generic-ID videos; outer original-val patients exclude all documented ancestral exposure",
                                  fresh_stenosis_heads_jointly_trained=True, pressure_timing_verified=False)
        if args.input_protocol_manifest:
            config["evaluation_input_protocol"]=json.loads(Path(args.input_protocol_manifest).read_text())
            config["evaluation_input_protocol_sha256"]=sha256_file(args.input_protocol_manifest)
        resume_id = (out/"wandb_url.txt").read_text().strip().rsplit("/",1)[-1] if args.resume_latest and (out/"wandb_url.txt").exists() else None
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step5-physiology", name=out.name,
                         config=config, dir=str(out), id=resume_id, resume="must" if resume_id else None, allow_val_change=True)
        (out / "wandb_url.txt").write_text(run.url + "\n")
        artifact=wandb.Artifact(out.name+"-source",type="source")
        for snapshot in out.glob("physiology_source_*.py"):artifact.add_file(str(snapshot))
        run.log_artifact(artifact)
    if not training:
        eval_rows = pd.read_parquet(args.evaluate_studies) if args.evaluate_studies else studies[studies.Split.eq("test")]
        if args.val_limit:
            eval_rows = eval_rows.iloc[:args.val_limit]
        if (out / f"{args.evaluate_prefix}_pressure_predictions.parquet").exists():
            raise RuntimeError("This checkpoint/cohort was already evaluated in this output folder")
        selected_runtime = source["args"]
        for key in ("max_views", "full_res", "crop_res", "crops_per_group", "geometry_dim"):
            if getattr(args,key) != selected_runtime[key]:
                raise ValueError(f"Inference {key} differs from validation-selected configuration")
        score, audit = predict(model, eval_rows, labels[labels.StudyInstanceUID.isin(eval_rows.uid)], args, out, args.evaluate_prefix)
        metrics = physiology_metrics(score, args.bootstrap); metrics.to_csv(out / f"{args.evaluate_prefix}_metrics.csv", index=False)
        plot_pressure(score, out, args.evaluate_prefix)
        if run:
            import wandb
            run.log({"metrics":wandb.Table(dataframe=metrics), "physiology":wandb.Image(str(out / f"{args.evaluate_prefix}_physiology.png")),
                     "own_masks":wandb.Image(str(out / f"{args.evaluate_prefix}_masks.png"))})
            run.summary.update({f"{args.evaluate_prefix}/{r.subset}_auroc":r.auroc for r in metrics.itertuples()})
        print(metrics.to_string(index=False), flush=True)
        (out / f"{args.evaluate_prefix}_complete.json").write_text(json.dumps(dict(checkpoint_sha256=sha256_file(args.checkpoint),
                prefix=args.evaluate_prefix,n_studies=len(eval_rows),n_pressure_rows=len(score),test_used_for_selection=False),indent=2)+"\n")
        if run: run.finish()
        return
    tr, va = selected_studies(args, studies)
    if not args.input_protocol_manifest:
        raise ValueError("Strict train/selection bags require a frozen protocol manifest")
    for frame in (tr, va):
        if not frame.files.map(lambda x: 1 <= len(x) <= args.max_views).all():
            raise ValueError("Strict fold has an empty or over-cap input bag")
    if args.train_limit: tr = tr.iloc[:args.train_limit]
    if args.val_limit: va = va.iloc[:args.val_limit]
    assert not set(tr.patient_id_anon) & set(va.patient_id_anon)
    test_patients = set(studies.loc[studies.Split.eq("test"), "patient_id_anon"])
    assert not (set(tr.patient_id_anon) | set(va.patient_id_anon)) & test_patients
    train_labels = labels[labels.StudyInstanceUID.isin(tr.uid)]
    val_labels = labels[labels.StudyInstanceUID.isin(va.uid)]
    label_by_uid = {u:g for u,g in train_labels.groupby("StudyInstanceUID")}
    with torch.no_grad():
        # Begin at training-only pressure means/abnormality priors. Zero final
        # weights and an effective batch of8 stabilize this new large input head.
        model.physiology_head.net[-1].weight.zero_()
        for k, kind in enumerate(("FFR", "iFR")):
            sub = train_labels[train_labels.kind.eq(kind)]
            if len(sub):
                mean = np.clip(sub.value.mean()/1.05, .01, .99)
                model.physiology_head.net[-1].bias[k] = float(np.log(mean/(1-mean)))
                prevalence = np.clip(sub.abnormal.mean(), .01, .99)
                model.physiology_head.net[-1].bias[k+2] = float(np.log(prevalence/(1-prevalence)))
    normalization_info = dict(fitted_on="training studies only", n_studies=0, study_uids_sha256=None)
    if args.geometry_dim:
        model.eval(); geometry = []; calibration_uids = []
        with torch.inference_mode():
            subset = tr.sample(n=min(len(tr), args.geometry_calibration_studies), random_state=args.seed)
            for sample in DataLoader(PhysiologyClips(subset, model.groups, args.max_views), batch_size=1,
                                     collate_fn=one_study, num_workers=args.workers):
                result = forward(model, sample["clips"], args)
                geometry.append(result["measurements"].detach().cpu()); calibration_uids.append(sample["uid"])
                del result
        if not geometry:
            raise ValueError("Geometry normalization needs at least one training study")
        geometry_tensor = torch.cat(geometry)
        model.physiology_head.set_geometry_normalization(geometry_tensor)
        normalization_info.update(n_studies=len(geometry), n_studies_with_valid_profile=int(geometry_tensor[:,-1].gt(0).sum()),
                                  finite_observations_per_feature=torch.isfinite(geometry_tensor).sum(0).tolist(),
                                  study_uids_sha256=hashlib.sha256("\n".join(calibration_uids).encode()).hexdigest())
        print("Training-only geometry calibration", normalization_info, flush=True)
    manifest = dict(train_studies=len(tr), train_pressure_rows=len(train_labels), val_studies=len(va), val_pressure_rows=len(val_labels),
                    train_patients=tr.patient_id_anon.nunique(), val_patients=va.patient_id_anon.nunique(),
                    patient_overlap=0, test_used_for_selection=False, warmstart_sha256=sha256_file(args.checkpoint),
                    geometry_normalization=normalization_info, args=vars(args),
                    train_uids_sha256=hashlib.sha256("\n".join(tr.uid).encode()).hexdigest(),
                    val_uids_sha256=hashlib.sha256("\n".join(va.uid).encode()).hexdigest())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    mask_data = CachedMasks(args.mask_manifest, "train", augment=True) if args.train_blocks else None
    if mask_data is not None and any(r.get("source") != "arcade" for r in mask_data.rows):
        raise ValueError("Use an external ARCADE-only mask manifest for patient-grouped physiology training")
    if mask_data is not None and mask_data.metadata["base_encoder_sha256"] != source["lineage"]["base_encoder_sha256"]:
        raise ValueError("Strict mask retention requires freshly recomputed fixed-SSL ARCADE cache")
    optimizer = torch.optim.AdamW([
        dict(params=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith("enc.")], lr=args.encoder_lr),
        dict(params=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith("physiology_head.")], lr=args.head_lr),
        dict(params=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith("head.")], lr=args.stenosis_head_lr),
        dict(params=[p for n,p in model.named_parameters() if p.requires_grad and not n.startswith(("enc.","physiology_head.","head."))], lr=args.pool_lr),
    ], weight_decay=.01)
    threshold = torch.tensor([.5 if g=="left_main" else .7 for g in model.groups],device=args.device)
    class_weight = torch.ones(26,device=args.device); class_weight[0]=.15; class_weight[list(DISTAL_CLASSES)]=3
    history, timings, retention_batches, gradient_audits, best = [], [], [], [], -np.inf
    expected = dict(initial_bundle_sha256=sha256_file(args.checkpoint),
                    train_rows_sha256=sha256_file(Path(args.split_dir)/"train_studies.parquet"),
                    select_rows_sha256=sha256_file(Path(args.split_dir)/"select_studies.parquet"),
                    labels_sha256=sha256_file(Path(args.cohort)/"strict_labels.parquet"),
                    protocol_sha256=sha256_file(args.input_protocol_manifest), source_hashes=source_hashes,
                    args={k:v for k,v in vars(args).items() if k!="resume_latest"})
    checkpoints = Checkpoints(out, expected)
    start_epoch, start_cursor, optimizer_updates, restored_losses = 0, 0, 0, []
    if args.resume_latest:
        restored = checkpoints.load(model,optimizer,args.device)
        start_epoch, start_cursor = restored["epoch"], restored["cursor"]
        state = restored["extra"]
        history, timings, retention_batches, gradient_audits, best = (state[k] for k in ("history","timings","retention_batches","gradient_audits","best"))
        optimizer_updates, restored_losses = state["optimizer_updates"], state["epoch_losses"]
        normalization_info = state["normalization_info"]
        del restored
    elif checkpoints.pointer.exists():
        raise RuntimeError("Existing strict fold has a committed resume state; use --resume-latest")
    epochs = 1 if args.command=="smoke" else args.epochs
    for epoch in range(start_epoch,epochs):
        model.train(); model.mask_decoder.eval()
        if not args.train_blocks: model.enc.eval()
        losses=list(restored_losses) if epoch==start_epoch else []; epoch_start=time.monotonic(); optimizer.zero_grad(set_to_none=True)
        pending=[]
        limit=args.steps_per_epoch or (2 if args.command=="smoke" else 0)
        effective_steps=min(len(tr),limit) if limit else len(tr)
        cursor=start_cursor if epoch==start_epoch else 0
        order=study_order(len(tr),args.seed,epoch,ordered=args.ordered_smoke)
        selected=tr.iloc[order[cursor:effective_steps]].reset_index(drop=True)
        # Worker RNG does not enter augmentation. A dedicated loader generator
        # also prevents iterator creation from consuming model/dropout RNG.
        dl=DataLoader(PhysiologyClips(selected,model.groups,args.max_views,training=True,seed=args.seed,epoch=epoch),
                      batch_size=1,collate_fn=one_study,shuffle=False,num_workers=args.workers,persistent_workers=False,
                      generator=torch.Generator().manual_seed(args.seed+100000+epoch))
        for offset,sample in enumerate(dl):
            step=cursor+offset
            start=time.monotonic()
            full_views=min(len(sample["clips"]),args.max_views)
            if pending and sum(p["views"] for p in pending)+full_views>args.ccc_max_batch_views:
                retention_batches.append(backward_study_batch(pending,threshold,args.stenosis_weight,args.accumulation_steps));pending=[]
            result=forward(model,sample["clips"],args); q=label_by_uid[sample["uid"]]
            pred={k:v.expand(len(q)) for k,v in result["physiology"].items()}
            loss=physiology_loss(pred,torch.tensor(q.value.to_numpy(float),device=args.device),
                                 torch.tensor(q.kind.eq("FFR").to_numpy(bool),device=args.device))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite pressure loss in strict training")
            y=sample["severity"].to(args.device)
            mask_aux_calls = []
            if mask_data is not None and args.mask_weight and step%args.mask_every==0:
                m=mask_data[np.random.randint(len(mask_data))]; image=m["frames"].to(args.device)[None]
                hook = model.enc.register_forward_hook(lambda *_: mask_aux_calls.append(1))
                try:
                    with amp(args.device):
                        tokens=model.encode(image.expand(-1,16,-1,-1)).reshape(1,8,-1,model.enc.embed_dim).mean(1)
                        z=model.mask_decoder(tokens,image,(1,image.shape[-2]//16,image.shape[-1]//16))
                        retain,_=segmentation_loss(z,m["target"].to(args.device)[None],class_weight)
                finally:
                    hook.remove()
                assert len(mask_aux_calls) == 1
                loss=loss+args.mask_weight*retain
            pending.append(dict(loss=loss,severity=result["severity"].float()/100,binary=result["binary_logits"].float(),target=y,views=full_views))
            apply_update=(step+1)%args.accumulation_steps==0 or step+1==effective_steps
            if len(pending)>=2 or full_views>=args.ccc_max_batch_views or apply_update:
                retention_batches.append(backward_study_batch(pending,threshold,args.stenosis_weight,args.accumulation_steps));pending=[]
            if apply_update:
                if args.gradient_audit:
                    gradient_audits.append(dict(epoch=epoch,step=step,families=gradient_health(model)))
                    (out/"gradient_audit.json").write_text(json.dumps(gradient_audits,indent=2)+"\n")
                remainder=(step+1)%args.accumulation_steps
                if remainder:
                    for param in model.parameters():
                        if param.grad is not None: param.grad.mul_(args.accumulation_steps/remainder)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1,error_if_nonfinite=True)
                optimizer.step(); optimizer.zero_grad(set_to_none=True)
                optimizer_updates+=1
            if str(args.device).startswith("cuda"): torch.cuda.synchronize(args.device)
            timing=dict(epoch=epoch,step=step,seconds=time.monotonic()-start,crops=len(result["crop_specs"]),encoder_passes=result["encoder_passes"],
                        actual_study_encoder_calls=result["actual_study_encoder_calls"],
                        mask_retention_encoder_calls=len(mask_aux_calls),
                        full_views=full_views,optimizer_step_applied=apply_update,
                        peak_allocated_gib=torch.cuda.max_memory_allocated(args.device)/1024**3 if str(args.device).startswith("cuda") else 0)
            timings.append(timing); losses.append(float(loss.detach()))
            if step==0: study_mask_image(result,sample["clips"][0],out/"train_masks.png")
            if step%25==0: print(json.dumps(dict(loss=float(loss.detach()),**timing)),flush=True)
            del result,loss,pred
            if apply_update and (optimizer_updates%args.checkpoint_every_updates==0 or step+1==effective_steps):
                assert not pending
                checkpoints.save(model,optimizer,args.device,epoch,step+1,
                    dict(history=history,timings=timings,retention_batches=retention_batches,gradient_audits=gradient_audits,
                         best=best,optimizer_updates=optimizer_updates,epoch_losses=losses,normalization_info=normalization_info))
            if limit and step+1>=limit: break
        epoch_prefix=f"epoch_{epoch:02d}_val"
        scored,audit=predict(model,va,val_labels,args,out,epoch_prefix)
        metrics=physiology_metrics(scored); score=float(metrics.loc[metrics.subset.eq("all"),"auroc"].iloc[0])
        row=dict(epoch=epoch,train_loss=float(np.mean(losses)),val_auroc=score,seconds=time.monotonic()-epoch_start)
        history.append(row); pd.DataFrame(history).to_csv(out/"history.csv",index=False)
        metrics.to_csv(out/"latest_val_metrics.csv",index=False)
        metrics.to_csv(out/f"{epoch_prefix}_metrics.csv",index=False)
        save_bundle(model,out/f"epoch_{epoch:02d}.pt",head_cfg,source,args,normalization_info,epoch=epoch,val_auroc=score,
                    selection_status="provisional pending identity-only ancestry audit",cohort_audit=cohort_audit)
        epoch_study_predictions=pd.read_parquet(out/f"{epoch_prefix}_study_predictions.parquet")
        write_inference_manifest(epoch_study_predictions,audit,args,out,epoch_prefix,out/f"epoch_{epoch:02d}.pt")
        if score>best or (epoch==0 and not np.isfinite(score)):
            best=score; save_bundle(model,out/"best.pt",head_cfg,source,args,normalization_info,epoch=epoch,val_auroc=score)
            scored.to_parquet(out/"selected_val_pressure_predictions.parquet",index=False)
            metrics.to_csv(out/"selected_val_metrics.csv",index=False);plot_pressure(scored,out,"selected_val")
        pd.DataFrame(timings).to_csv(out/"training_timings.csv",index=False)
        pd.DataFrame(retention_batches).to_csv(out/"retention_batches.csv",index=False)
        info=dict(train_step_median_seconds=float(np.median([x["seconds"] for x in timings])),
                  train_step_mean_seconds=float(np.mean([x["seconds"] for x in timings])),
                  validation_step_mean_seconds=float(np.mean([x["seconds"] for x in audit])),
                  peak_allocated_gib=float(max(x["peak_allocated_gib"] for x in timings)),
                  max_study_encoder_passes=int(max(x["encoder_passes"] for x in timings)),
                  train_blocks=args.train_blocks,train_studies=len(tr),val_studies=len(va),
                  geometry_dim=args.geometry_dim,checkpoint_sha256=manifest["warmstart_sha256"],
                  paired_retention_batches=sum(x["studies"]>=2 for x in retention_batches),
                  ccc_eligible_batches=sum(x["ccc_valid_segments"]>0 for x in retention_batches))
        (out/"timing_summary.json").write_text(json.dumps(info,indent=2)+"\n")
        if run:
            import wandb
            run.log(row|{"val_results":wandb.Table(dataframe=metrics),"own_masks":wandb.Image(str(out/f"{epoch_prefix}_masks.png")),
                          "physiology":wandb.Image(str(out/"selected_val_physiology.png"))})
            run.summary.update(info|dict(best_val_auroc=best,test_evaluated=False,physiology_gate_met=False))
        print(json.dumps(row|info),flush=True)
        checkpoints.save(model,optimizer,args.device,epoch+1,0,
            dict(history=history,timings=timings,retention_batches=retention_batches,gradient_audits=gradient_audits,
                 best=best,optimizer_updates=optimizer_updates,epoch_losses=[],normalization_info=normalization_info))
    (out/"training_complete.json").write_text(json.dumps(dict(completed_epochs=epochs,selected_val_auroc=best,
                selected_checkpoint_sha256=sha256_file(out/"best.pt"),test_evaluated=False,
                scope="timing smoke only" if args.command=="smoke" else "validation-selected physiology training"),indent=2)+"\n")
    if run: run.finish()


if __name__ == "__main__":
    main()
