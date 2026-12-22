"""Representative/worst-case joint gradient and deployment budget benchmark.

No endpoint test or performance selection occurs. The benchmark uses the same
optimizer, view-bounded graph accumulator, mask loss and raw validation input
assembly as integrated_study.py. Its temporary weight updates are not promoted.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from integrated_batching import ViewBoundedStudyBatch, mask_retention_loss
from integrated_cache import memory_limit
from integrated_data import CachedMasks, StudyClips, sha256_file
from integrated_model import DISTAL_CLASSES
from integrated_study import amp, configure_study_training, load_model, measured_forward, study_mask_image


def choose_by_views(rows, targets, max_views=12):
    counts = rows.files.map(len).clip(upper=max_views)
    selected, used = [], set()
    for target in targets:
        rank = pd.DataFrame({"distance": (counts-target).abs(), "uid": rows.uid.astype(str)}, index=rows.index)
        rank = rank[~rank.uid.isin(used)].sort_values(["distance", "uid"])
        index = rank.index[0]
        selected.append(index)
        used.add(str(rows.at[index, "uid"]))
    return rows.loc[selected].reset_index(drop=True)


def verified_timing_examples(rows, targets, groups, out, split):
    """Timing-only examples with fully loaded original first12 bags, no refill.

    Failed candidates remain in the corpus/protocol and are recorded for the
    shared audit. Choosing another timing example never changes a study's bag.
    """
    counts = rows.files.map(len).clip(upper=12)
    used, selected, samples, failures = set(), [], [], []
    for target in targets:
        rank = pd.DataFrame({"distance": (counts-target).abs(), "uid": rows.uid.astype(str)}, index=rows.index)
        rank = rank[~rank.uid.isin(used)].sort_values(["distance", "uid"])
        accepted = False
        for index in rank.index[:30]:
            used.add(str(rows.at[index, "uid"]))
            start = time.monotonic()
            try:
                sample = StudyClips(rows.loc[[index]].reset_index(drop=True), groups, 12)[0]
            except Exception as error:
                failures.append({"uid": str(rows.at[index, "uid"]), "target_views": target,
                                 "error": str(error), "classification": "unresolved timing-preflight failure; shared inventory decides exclusion"})
                continue
            sample["benchmark_io_seconds"] = time.monotonic()-start
            selected.append(index)
            samples.append(sample)
            accepted = True
            break
        if not accepted:
            raise RuntimeError(f"No verified timing example near {target} views within30outcome-blind candidates")
    (out/f"{split}_preflight_failures.json").write_text(json.dumps(failures, indent=2))
    rows.loc[selected].to_parquet(out/f"{split}_preflight_selected_studies.parquet", index=False)
    (out/f"{split}_full_decode_positive_evidence.json").write_text(json.dumps(
        [{"StudyInstanceUID": s["uid"], "FileNames": [v["FileName"] for v in s["video_provenance"]],
          "video_provenance": s["video_provenance"]} for s in samples], indent=2))
    return rows.loc[selected].reset_index(drop=True), samples


def fit_nonnegative_timing(records, time_key):
    x = np.asarray([r["full_views"] for r in records], float)
    y = np.asarray([r[time_key] for r in records], float)
    if np.ptp(x) == 0:
        return np.array([float(y.mean()), 0.])
    coef = np.linalg.lstsq(np.stack((np.ones_like(x), x), 1), y, rcond=None)[0]
    return np.maximum(coef, 0.)


def projected_seconds(rows, model_fit, io_fit, workers=4):
    views = rows.files.map(len).clip(upper=12).to_numpy(float)
    compute = model_fit[0]+model_fit[1]*views
    io = io_fit[0]+io_fit[1]*views
    return float(np.maximum(compute, io/max(workers, 1)).sum())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preparation", default="integrated_joint_canonical_raw_v1")
    p.add_argument("--out", default="integrated_joint_budget_v2")
    p.add_argument("--device", default="cuda:3")
    p.add_argument("--memory-gb", type=float, default=16)
    p.add_argument("--train-blocks", type=int, default=1)
    p.add_argument("--decoder-variant", choices=("v1", "multilayer_v2"), default="multilayer_v2")
    p.add_argument("--wandb", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(37)
    np.random.seed(37)
    memory_limit(a.device, a.memory_gb)
    root, out = Path(a.preparation), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    preparation = json.loads((root / "preparation.json").read_text())
    tr, va = pd.read_parquet(root / "train_study_labels.parquet"), pd.read_parquet(root / "val_study_labels.parquet")
    args = SimpleNamespace(checkpoint=preparation["checkpoint"], device=a.device, train_blocks=a.train_blocks,
                           decoder_variant=a.decoder_variant, multilayer_blocks="5,11,17",
                           train_mask_decoder=False, activation_checkpointing=True,
                           lr=1e-4, encoder_lr=1e-6, head_lr=1e-4, decoder_lr=1e-4,
                           full_res=224, crop_res=224, max_views=12, crops_per_group=1)
    # Preflight changes only which examples time the implementation, never the
    # frozen corpus or first12file ordering. All failures are retained above.
    from integrated_model import ALL_SEGMENTS
    train_sample, train_samples = verified_timing_examples(tr, [1, 3, 6, 6, 12, 12], ALL_SEGMENTS, out, "train")
    val_counts = va.files.map(len).clip(upper=12)
    val_sample, val_samples = verified_timing_examples(va, [int(val_counts.median()), int(val_counts.quantile(.9)), 12], ALL_SEGMENTS, out, "val")
    model, lineage, _ = load_model(args)
    optimizer, trainable = configure_study_training(model, args, True)
    mask_data = CachedMasks(preparation["mask_manifest"], "train")
    threshold = torch.tensor([.5 if g == "left_main" else .7 for g in model.groups], device=a.device)
    weights = torch.ones(26, device=a.device)
    weights[0], weights[list(DISTAL_CLASSES)] = .15, 3
    config = {**vars(a), "scope": "timing/gradient smoke only; no validation accuracy or target claims",
              "canonical_cohort_sha256": preparation["canonical_cohort_sha256"],
              "ancestry_audit_complete": preparation["ancestry_audit_complete"],
              "checkpoint_sha256": preparation["checkpoint_sha256"],
              "mask_manifest_sha256": preparation["mask_manifest_sha256"],
              "selected_train_views": train_sample.files.map(len).clip(upper=12).tolist(),
              "selected_val_views": val_sample.files.map(len).clip(upper=12).tolist(),
              "graph_budget_views": 12, "optimizer_studies": 2,
              "readability_scope": "timing examples fully decoded; original first12 bags unchanged, no refill; complete corpus readability freeze pending",
              "note": "optimizer budget2forces real AdamW state allocation during this short benchmark; candidate budget8also fits after graph release"}
    run = None
    if a.wandb:
        import wandb
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step3-seg-aware",
                         name=out.name, job_type="integrated-joint-budget", config=config)
        (out / "wandb_url.txt").write_text(run.url+"\n")
    model.train()
    model.mask_decoder.eval()
    gradient_evidence, gradient_handles = {}, []
    if hasattr(model.mask_decoder, "intermediate_gate"):
        watched = {"mask_decoder.intermediate_gate"} | {f"mask_decoder.intermediate_proj.{i}.1.weight" for i in model.block_indices}
        first_encoder = next(n for n,p in model.named_parameters() if n.startswith("enc.") and p.requires_grad)
        watched.add(first_encoder)
        for name, parameter in model.named_parameters():
            if name not in watched:
                continue
            gradient_evidence[name] = {"backward_calls": 0, "max_abs_gradient": 0., "all_finite": True}
            def observe(gradient, name=name):
                entry = gradient_evidence[name]
                entry["backward_calls"] += 1
                entry["max_abs_gradient"] = max(entry["max_abs_gradient"], float(gradient.detach().abs().max()))
                entry["all_finite"] = entry["all_finite"] and bool(torch.isfinite(gradient).all())
            gradient_handles.append(parameter.register_hook(observe))
    accumulator = ViewBoundedStudyBatch(optimizer, trainable, threshold, max_views=12,
                                        max_studies=2, optimizer_studies=2, severity_loss="mae_ccc")
    train_records, val_records, provenance = [], [], []
    for i, sample in enumerate(train_samples):
        io_seconds = sample["benchmark_io_seconds"]
        views = len(sample["clips"])
        torch.cuda.synchronize(a.device)
        torch.cuda.reset_peak_memory_stats(a.device)
        start = time.monotonic()
        accumulator.before_study(views)
        result = measured_forward(model, sample["clips"], args)
        auxiliary = result["severity"].new_zeros((), dtype=torch.float32)
        mask_components = {}
        if i % 4 == 0:
            retain, mask_components = mask_retention_loss(model, mask_data[np.random.randint(len(mask_data))], a.device, weights, amp)
            auxiliary = .2*retain
        accumulator.add(result["severity"].float()/100, result["binary_logits"].float(),
                        sample["severity"].to(a.device), auxiliary, views, uid=sample["uid"])
        if i+1 == len(train_samples):
            accumulator.finish()
        torch.cuda.synchronize(a.device)
        record = {"uid": sample["uid"], "full_views": views, "own_crops": len(result["crop_specs"]),
                  "io_seconds": io_seconds, "model_seconds": time.monotonic()-start,
                  "peak_allocated_gib": torch.cuda.max_memory_allocated(a.device)/1024**3,
                  "measured_encoder_calls": result["measured_encoder_calls"], **{f"mask_{k}":v for k,v in mask_components.items()}}
        if hasattr(model.mask_decoder, "intermediate_gate"):
            record["intermediate_gate_abs_sum"] = float(model.mask_decoder.intermediate_gate.detach().abs().sum())
        train_records.append(record)
        provenance.append({"split": "train", "uid": sample["uid"], "videos": sample["video_provenance"]})
        if i == 0:
            study_mask_image(result, sample["clips"][0], out / "train_masks.png")
        print(json.dumps({"stage": "train", **record}), flush=True)
        pd.DataFrame(train_records).to_csv(out / "train_timings.csv", index=False)
        del result, auxiliary
    for handle in gradient_handles:
        handle.remove()
    (out / "gradient_evidence.json").write_text(json.dumps(gradient_evidence, indent=2))
    if any(not item["all_finite"] or not item["max_abs_gradient"] for item in gradient_evidence.values()):
        raise RuntimeError("Multilayer/encoder gradient evidence is missing or nonfinite")
    model.eval()
    with torch.inference_mode():
        for i, sample in enumerate(val_samples):
            io_seconds = sample["benchmark_io_seconds"]
            torch.cuda.synchronize(a.device)
            torch.cuda.reset_peak_memory_stats(a.device)
            start = time.monotonic()
            result = measured_forward(model, sample["clips"], args)
            torch.cuda.synchronize(a.device)
            record = {"uid": sample["uid"], "full_views": len(sample["clips"]), "own_crops": len(result["crop_specs"]),
                      "io_seconds": io_seconds, "model_seconds": time.monotonic()-start,
                      "peak_allocated_gib": torch.cuda.max_memory_allocated(a.device)/1024**3,
                      "measured_encoder_calls": result["measured_encoder_calls"]}
            val_records.append(record)
            provenance.append({"split": "val", "uid": sample["uid"], "videos": sample["video_provenance"]})
            if i == 0:
                study_mask_image(result, sample["clips"][0], out / "raw_val_masks.png")
            print(json.dumps({"stage": "val", **record}), flush=True)
            del result
    pd.DataFrame(val_records).to_csv(out / "val_timings.csv", index=False)
    pd.DataFrame(accumulator.records).to_csv(out / "graph_batches.csv", index=False)
    train_fit = fit_nonnegative_timing(train_records, "model_seconds")
    train_io = fit_nonnegative_timing(train_records, "io_seconds")
    val_fit = fit_nonnegative_timing(val_records, "model_seconds")
    val_io = fit_nonnegative_timing(val_records, "io_seconds")
    train_seconds = projected_seconds(tr, train_fit, train_io)
    val_seconds = projected_seconds(va, val_fit, val_io)
    cap = min(3000, len(tr))
    summary = {**config, "train_studies": len(tr), "val_studies": len(va),
               "train_available_videos": int(tr.files.map(len).sum()), "val_raw_available_videos": int(va.files.map(len).sum()),
               "train_model_mean_seconds": float(np.mean([r["model_seconds"] for r in train_records])),
               "val_model_mean_seconds": float(np.mean([r["model_seconds"] for r in val_records])),
               "peak_allocated_gib": max(r["peak_allocated_gib"] for r in train_records+val_records),
               "max_measured_encoder_calls": max(r["measured_encoder_calls"] for r in train_records+val_records),
               "optimizer_updates_executed": accumulator.optimizer_updates,
               "singleton_graph_batches": sum(r["studies"] == 1 for r in accumulator.records),
               "paired_graph_batches": sum(r["studies"] == 2 for r in accumulator.records),
               "ccc_eligible_graph_batches": sum(r["ccc_valid_segments"] > 0 for r in accumulator.records),
               "max_retained_graph_views": max(r["full_views"] for r in accumulator.records),
               "intermediate_gate_values_after_smoke": model.mask_decoder.intermediate_gate.detach().cpu().tolist() if hasattr(model.mask_decoder, "intermediate_gate") else None,
               "gradient_evidence": gradient_evidence,
               "projection": {"method": "nonnegative linear fit to observed model and serial I/O seconds vs capped view count;4workers overlap I/O; shared GPU load may change",
                              "train_model_fit_intercept_slope": train_fit.tolist(), "val_model_fit_intercept_slope": val_fit.tolist(),
                              "full_training_one_epoch_hours": train_seconds/3600, "full_validation_one_epoch_hours": val_seconds/3600,
                              "three_complete_train_and_val_epochs_hours": 3*(train_seconds+val_seconds)/3600,
                              "three_3000study_train_epochs_plus_full_val_hours": 3*(train_seconds*cap/len(tr)+val_seconds)/3600,
                              "full_three_epoch_serial_observed_worst_hours": 3*(len(tr)*max(r["model_seconds"]+r["io_seconds"] for r in train_records)+len(va)*max(r["model_seconds"]+r["io_seconds"] for r in val_records))/3600},
               "video_provenance": provenance, "target_gates_claimed": False, "test_used": False}
    (out / "benchmark_summary.json").write_text(json.dumps(summary, indent=2))
    if run:
        import wandb
        run.log({"train_timings": wandb.Table(dataframe=pd.DataFrame(train_records)),
                 "val_timings": wandb.Table(dataframe=pd.DataFrame(val_records)),
                 "graph_batches": wandb.Table(dataframe=pd.DataFrame(accumulator.records).drop(columns="study_uids")),
                 "raw_val_masks": wandb.Image(str(out / "raw_val_masks.png"))})
        run.summary.update({k:v for k,v in summary.items() if isinstance(v, (int,float,bool,str))})
        run.finish()
    print(json.dumps({k:v for k,v in summary.items() if k != "video_provenance"}), flush=True)


if __name__ == "__main__":
    main()
