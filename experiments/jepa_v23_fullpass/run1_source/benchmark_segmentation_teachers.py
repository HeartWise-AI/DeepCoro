"""Pinned released-seven versus ARCADE-adapted-three reference experiment.

This compares offline teachers on the same public ARCADE validation images.
It never edits integrated model weights, pseudo-label caches or clinical bags.
The adapted checkpoints were selected on ARCADE validation; teacher patient
ancestry is unverified, and this cannot satisfy the corrected-MHI Dice gate.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import sys
import time

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.morphology import skeletonize
import torch

REPO = Path(__file__).resolve().parents[2]
if (REPO/"deepcoro").is_dir():
    sys.path.insert(0, str(REPO))
from deepcoro.hub import DEFAULT_REPO_ID, DEFAULT_REVISION, SEGMENTATION_FILES, resolve_models
from deepcoro.models import choose_model, load_state_dict
from deepcoro.preprocessing import process_image
from deepcoro.segments import retinanet_artery_labels

GROUPS = {"dist_lad": (8,), "dist_lcx": (16,), "dist_rca": (3,), "pda": (4, 19),
          "posterolateral": (20, 21, 22, 23)}
NCLASS = 26
ARCADE = Path("/media/data1/datasets/DeepCoro_CLIP/arcade/syntax")


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+".tmp")
    def clean(item):
        if isinstance(item, dict):
            return {str(k):clean(v) for k,v in item.items()}
        if isinstance(item, (tuple, list)):
            return [clean(v) for v in item]
        if isinstance(item, (float, np.floating)) and not np.isfinite(item):
            return None
        if isinstance(item, np.generic):
            return item.item()
        return item
    temporary.write_text(json.dumps(clean(value), indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def architecture(filename):
    return re.search(r"_model_([^_]+)_", str(filename)).group(1)


def load_member(spec, device):
    if sha(spec["path"]) != spec["sha256"]:
        raise ValueError("Teacher checkpoint bytes changed")
    model = choose_model(spec["architecture"])
    model.load_state_dict(load_state_dict(spec["path"]), strict=True)
    return model.to(device).eval().requires_grad_(False)


def audit_member(path, member, arch, condition):
    path = Path(path).resolve()
    state = load_state_dict(path)
    model = choose_model(arch)
    model.load_state_dict(state, strict=True)
    output_weights = {k:list(v.shape) for k,v in state.items() if k.startswith("segmentation_head")}
    if not any(v[0] == NCLASS for v in output_weights.values() if v):
        raise ValueError("Teacher decoder is not a26-channel anatomical model")
    if not all(torch.isfinite(v).all() for v in state.values() if v.is_floating_point()):
        raise ValueError("Nonfinite teacher checkpoint tensors")
    record = {"condition": condition, "member_index": member, "architecture": arch,
              "path": str(path), "sha256": sha(path), "bytes": path.stat().st_size,
              "parameters": sum(p.numel() for p in model.parameters()), "state_tensor_count": len(state),
              "decoder_output_shapes": output_weights, "strict_constructor_load": True,
              "encoder": model.encoder.__class__.__name__, "encoder_input_channels": 3,
              "output_activation": "identity/raw logits", "patient_training_ancestry_verified": False}
    actual_activation = model.segmentation_head[-1].activation.__class__.__name__
    if actual_activation != "Identity":
        raise ValueError("Canonical raw-logit aggregation requires an identity output activation")
    record["output_activation_module"] = actual_activation
    del state, model
    gc.collect()
    print(json.dumps({"audited_teacher": condition, "member": member, "architecture": arch, "sha256": record["sha256"]}), flush=True)
    return record


def native_pair(record):
    from pycocotools import mask as cmask
    image = cv2.imread(record["image_path"], cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Unreadable pinned ARCADE PNG")
    target = np.zeros(image.shape, np.uint8)
    for annotation in sorted(record["annotations"], key=lambda a:-a["area"]):
        seg = annotation["segmentation"]
        rle = cmask.frPyObjects(seg, *image.shape) if isinstance(seg, list) or isinstance(seg.get("counts"), list) else seg
        if isinstance(rle, list):
            rle = cmask.merge(rle)
        label = int(annotation["category_id"])
        target[cmask.decode(rle) > 0] = label if label < NCLASS else 0
    return image, target


def prepare(args):
    out = Path(args.out).resolve()
    if (out/"preparation.json").exists():
        raise FileExistsError("Prepared teacher/data/source bytes are immutable; choose a new version")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    released_root = resolve_models(None, local_files_only=True)
    released = [audit_member(released_root/file, i, architecture(file), "released7") for i,file in enumerate(SEGMENTATION_FILES)]
    adapted = []
    for i in (0, 1, 2):
        arch = architecture(SEGMENTATION_FILES[i])
        path = Path(args.adapted_root)/f"m{i}_{arch}"/"best.pt"
        adapted.append(audit_member(path, i, arch, "adapted3"))
    mask_manifest = Path(args.mask_manifest).resolve()
    cache = json.loads(mask_manifest.read_text())
    cache_rows = {r["sample_id"]:r for r in cache["samples"] if r["source"] == "arcade" and r["split"] == "val"}
    if len(cache_rows) != 200:
        raise ValueError("Comparison requires exactly the same200validated ARCADE validation cache pairs")
    annotation_path = ARCADE/"val/annotations/val.json"
    coco = json.loads(annotation_path.read_text())
    annotations = {}
    for item in coco["annotations"]:
        annotations.setdefault(item["image_id"], []).append(item)
    samples = []
    inputs = out/"inputs"
    inputs.mkdir(exist_ok=True)
    for item in sorted(coco["images"], key=lambda x:x["id"]):
        sid = f"arcade_val_{item['id']}"
        old = cache_rows[sid]
        record = {"image_path": str(ARCADE/"val/images"/item["file_name"]), "annotations": annotations.get(item["id"], [])}
        image, target = native_pair(record)
        original_cache = Path(old["cache"])
        if not original_cache.is_absolute():
            original_cache = mask_manifest.parent/original_cache
        if sha(original_cache) != old["cache_sha256"] or sha(record["image_path"]) != old["image_sha256"]:
            raise ValueError("Corrected cache/image provenance changed")
        with np.load(original_cache) as z:
            if not np.array_equal(cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA), z["image"]):
                raise ValueError("Native image does not match the verified cached pixels")
            if not np.array_equal(cv2.resize(target, (224, 224), interpolation=cv2.INTER_NEAREST), z["target"]):
                raise ValueError("Native annotation mask does not match the verified cached target")
        path = inputs/f"{sid}.npz"
        np.savez_compressed(path, image=image, target=target)
        samples.append({"sample_id": sid, "image_id": int(item["id"]), "annotation_file_name": item["file_name"],
                        "image_path": record["image_path"], "image_sha256": sha(record["image_path"]),
                        "cache224_sha256": old["cache_sha256"], "input": str(path), "input_sha256": sha(path),
                        "shape": list(image.shape), "target_sha256": array_sha(target), "image_array_sha256": array_sha(image)})
    if len(samples) != 200 or set(cache_rows) != {r["sample_id"] for r in samples}:
        raise ValueError("Teacher comparison cohort differs from the verified200cache examples")
    mapping = [{"class_index": 0, "syntax_label": "background", "pipeline_name": "background"}]
    mapping += [{"class_index": c["id"], "syntax_label": c["name"], "pipeline_name": retinanet_artery_labels[c["id"]]}
                for c in coco["categories"] if c["id"] < NCLASS]
    # Every copied module is used from this frozen source root by GPU commands.
    source = out/"source"
    source.mkdir(exist_ok=True)
    shutil.copy2(Path(__file__), source/Path(__file__).name)
    repo = Path(__file__).resolve().parents[2]
    for file in (repo/"deepcoro").glob("*.py"):
        target = source/"deepcoro"/file.name
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(file, target)
    source_files = {str(p.relative_to(source)):sha(p) for p in sorted(source.rglob("*.py"))}
    atomic_json(source/"snapshot_manifest.json", {"files": source_files})
    prepared = {"state": "prepared", "schema": "deepcoro.teacher_comparison.arcade_val.v1", "split": "val", "n_images": 200,
                "released_repository": DEFAULT_REPO_ID, "released_revision": DEFAULT_REVISION,
                "teachers": {"released7": released, "adapted3": adapted}, "samples": samples,
                "annotation_path": str(annotation_path), "annotation_sha256": sha(annotation_path),
                "corrected_source_mask_manifest": str(mask_manifest), "corrected_source_mask_manifest_sha256": sha(mask_manifest),
                "class_mapping": mapping, "distal_groups": GROUPS,
                "annotation_stenosis_category26_instances": sum(a["category_id"] == 26 for a in coco["annotations"]),
                "anatomical_channel_count": 26, "stenosis_channel": "none; separate binary model is not part of this comparison",
                "preprocessing": "native grayscale uint8; CLAHE clipLimit2/grid8x8; framewise min-max; repeat3channels; zero-pad right/bottom to multiple32 with min128; unpad logits before aggregation",
                "aggregation": "softmax(float32 arithmetic mean of raw26-class member logits); hard label=argmax(mean logits); agreement=fraction of member argmax labels equal to that ensemble hard label",
                "precision": "float32 primary, including model forward; no TTA, seed/model averaging or probability averaging",
                "source_snapshot_sha256": sha(source/"snapshot_manifest.json"), "source_files": source_files,
                "runtime_versions": {name:importlib.metadata.version(name) for name in ("torch", "numpy", "opencv-contrib-python-headless", "segmentation-models-pytorch", "torchvision")},
                "teacher_patient_ancestry_verified": False, "adapted_checkpoint_selection_used_this_val_split": True,
                "corrected_MHI_reference_gate_met": False, "clinical_or_deployment_gate_claimed": False,
                "no_pseudo_cache_model_or_pilot_changes": True}
    prepared["comparison_fingerprint"] = fingerprint(prepared)
    atomic_json(out/"preparation.json", prepared)
    print(json.dumps({"prepared": str(out), "images": 200, "released_members": 7, "adapted_members": 3,
                      "comparison_fingerprint": prepared["comparison_fingerprint"]}), flush=True)


def validate_preparation(path):
    root = Path(path).resolve().parent
    prepared = json.loads(Path(path).read_text())
    old_fingerprint = prepared["comparison_fingerprint"]
    if fingerprint({k:v for k,v in prepared.items() if k != "comparison_fingerprint"}) != old_fingerprint:
        raise ValueError("Prepared teacher/data protocol fingerprint changed")
    source = root/"source"
    if sha(source/"snapshot_manifest.json") != prepared["source_snapshot_sha256"]:
        raise ValueError("Teacher comparison source snapshot manifest changed")
    for relative, digest in prepared["source_files"].items():
        if sha(source/relative) != digest:
            raise ValueError("Teacher comparison Python source changed")
    for name, version in prepared["runtime_versions"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError("Teacher comparison runtime library changed")
    for sample in prepared["samples"]:
        if sha(sample["input"]) != sample["input_sha256"]:
            raise ValueError("Pinned ARCADE image/target bytes changed")
    return prepared


def input_tensor(image, device):
    value = process_image(image)[None].repeat(1, 3, 1, 1).to(device)
    h, w = image.shape
    ph, pw = max(128, (h+31)//32*32), max(128, (w+31)//32*32)
    return torch.nn.functional.pad(value, (0, pw-w, 0, ph-h))


def aggregate_logits(member_logits):
    if member_logits.ndim != 5 or member_logits.shape[2] != NCLASS:
        raise ValueError("Expected member,batch,26,height,width raw logits")
    raw = member_logits.float()
    mean = raw.mean(0)
    prediction = mean.argmax(1)
    member_predictions = raw.argmax(2)
    votes = (member_predictions == prediction[None]).sum(0)
    agreement = votes.float()/len(raw)
    probability = mean.softmax(1)
    return probability, prediction, agreement, votes, member_predictions


@torch.inference_mode()
def infer_members(models, image, device):
    x = input_tensor(image, device)
    h, w = image.shape
    logits = torch.stack([model(x).float() for model in models])[..., :h, :w]
    if not torch.isfinite(logits).all():
        raise ValueError("Teacher returned nonfinite logits")
    probability, prediction, agreement, votes, member_predictions = aggregate_logits(logits)
    normalization_error = float((probability.sum(1)-1).abs().max())
    result = {"probabilities": probability[0].half().cpu().numpy(), "prediction": prediction[0].byte().cpu().numpy(),
              "agreement": agreement[0].half().cpu().numpy(), "agreement_vote_count": votes[0].byte().cpu().numpy(),
              "member_predictions": member_predictions[:, 0].byte().cpu().numpy()}
    return result, normalization_error


def sample_metrics(prediction, target, agreement):
    confusion = np.bincount((target.astype(np.int64)*NCLASS+prediction).ravel(), minlength=NCLASS**2).reshape(NCLASS, NCLASS)
    measurements = {}
    for group, classes in GROUPS.items():
        pm, gt = np.isin(prediction, classes), np.isin(target, classes)
        intersection, psize, gsize = int((pm & gt).sum()), int(pm.sum()), int(gt.sum())
        centerline = skeletonize(gt)
        # Native512 reference pixels; no spatial calibration or clinical-mm claim.
        close = ndimage.distance_transform_edt(~pm) <= 2 if pm.any() else np.zeros_like(pm)
        measurements[group] = {"intersection": intersection, "pred_pixels": psize, "gt_pixels": gsize,
                               "dice": 2*intersection/(psize+gsize) if psize+gsize else float("nan"),
                               "gt_centerline_pixels": int(centerline.sum()), "centerline_recalled_2px": int((close & centerline).sum()),
                               "agreement_sum_in_gt": float(agreement[gt].sum()), "gt_present": bool(gsize)}
    return confusion, measurements


def baseline_gate(manifest_path, pid):
    if Path(f"/proc/{pid}/stat").exists():
        raw = Path(f"/proc/{pid}/stat").read_text()
        if raw[raw.rfind(")")+2:].split()[0] != "Z":
            raise RuntimeError("Raw CLIP baseline process is still live; GPU1teacher work must wait")
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest.get("state") != "complete":
        raise ValueError("Raw CLIP finalized artifacts are not complete")
    prediction = Path(manifest_path).resolve().parent/"test_predictions.parquet"
    if sha(prediction) != manifest.get("runtime", {}).get("predictions_sha256"):
        raise ValueError("Raw CLIP committed prediction hash did not verify")
    table = pd.read_parquet(prediction)
    expected = [str(row["StudyInstanceUID"]) for row in manifest["studies"]]
    if len(table) != 3321 or table.index.has_duplicates or set(table.index.astype(str)) != set(expected):
        raise ValueError("Raw CLIP completed study coverage is not exactly3321unique pinned studies")
    shared = Path(manifest["shared_input_manifest"])
    if sha(shared) != manifest["shared_input_manifest_sha256"]:
        raise ValueError("Raw CLIP shared bag bytes changed")
    literal = json.loads(shared.read_text())
    if literal["study_video_sets_sha256"] != manifest["study_video_sets_sha256"] or literal["studies"] != manifest["studies"]:
        raise ValueError("Raw CLIP completed input bags differ from the frozen shared protocol")
    return {"manifest": str(Path(manifest_path).resolve()), "manifest_sha256": sha(manifest_path), "pid_terminal": pid,
            "state": manifest["state"], "prediction_sha256": sha(prediction), "verified_unique_studies": len(table),
            "shared_input_manifest_sha256": sha(shared)}


def run(args):
    prepared = validate_preparation(args.preparation)
    gate = baseline_gate(args.baseline_manifest, args.baseline_pid)
    if args.device != "cuda:1" or args.memory_gb > 8:
        raise ValueError("This comparison is authorized only oncuda1with at most8GiB")
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.cuda.set_device(args.device)
    total = torch.cuda.get_device_properties(args.device).total_memory
    torch.cuda.set_per_process_memory_fraction(args.memory_gb*1024**3/total, args.device)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out/"manifest.json").exists() and json.loads((out/"manifest.json").read_text()).get("state") == "complete":
        raise ValueError("Completed benchmark outputs are immutable")
    samples = prepared["samples"][:4] if args.command == "smoke" else prepared["samples"]
    if args.command == "benchmark" and not args.full_benchmark_authorized:
        raise ValueError("Report measured smoke cost and obtain root authorization before the full200benchmark")
    manifest = {"state": "running", "comparison_fingerprint": prepared["comparison_fingerprint"], "baseline_release_gate": gate,
                "command": args.command, "images": len(samples), "teacher_patient_ancestry_verified": False,
                "adapted_checkpoint_selection_used_this_val_split": True, "corrected_MHI_reference_gate_met": False,
                "clinical_or_deployment_gate_claimed": False, "device": args.device, "memory_cap_gib": args.memory_gb,
                "probability_dtype": "float16storage fromfloat32mean-logitsoftmax", "compute_dtype": "float32",
                "class_mapping": prepared["class_mapping"], "aggregation": prepared["aggregation"], "source_snapshot_sha256": prepared["source_snapshot_sha256"]}
    atomic_json(out/"manifest.json", manifest)
    wandb_run = None
    if args.wandb:
        import wandb
        wandb_run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step2-pseudolabels",
                               job_type="teacher-reference", name=f"released7_vs_adapted3_arcade_val_{args.command}",
                               config={**manifest, "scope": "compatibility/timing only" if args.command == "smoke" else "descriptive public-validation reference; not corrected-MHI gate"},
                               dir=str(out))
        manifest["wandb_url"] = wandb_run.url
    models, load_times = {}, {}
    for condition, specs in prepared["teachers"].items():
        started = time.monotonic()
        models[condition] = [load_member(spec, args.device) for spec in specs]
        torch.cuda.synchronize(args.device)
        load_times[condition] = time.monotonic()-started
    timings, case_records = [], []
    try:
        for sample in samples:
            with np.load(sample["input"]) as z:
                image, target = z["image"], z["target"]
            for condition in models:
                condition_dir = out/condition
                condition_dir.mkdir(exist_ok=True)
                start = time.monotonic()
                arrays, error = infer_members(models[condition], image, args.device)
                torch.cuda.synchronize(args.device)
                seconds = time.monotonic()-start
                path = condition_dir/f"{sample['sample_id']}.npz"
                np.savez_compressed(path, **arrays)
                confusion, values = sample_metrics(arrays["prediction"], target, arrays["agreement"].astype(np.float32))
                record = {"sample_id": sample["sample_id"], "condition": condition, "probability_npz": str(path),
                          "probability_npz_sha256": sha(path), "input_sha256": sample["input_sha256"], "metrics": values,
                          "confusion": confusion.tolist(), "normalization_max_abs_error_before_fp16": error}
                case_records.append(record)
                timings.append({"sample_id": sample["sample_id"], "condition": condition, "seconds": seconds,
                                "peak_allocated_gib": torch.cuda.max_memory_allocated(args.device)/1024**3,
                                "peak_reserved_gib": torch.cuda.max_memory_reserved(args.device)/1024**3})
                atomic_json(condition_dir/f"{sample['sample_id']}.json", record)
                print(json.dumps(timings[-1]), flush=True)
        pd.DataFrame(timings).to_csv(out/"timings.csv", index=False)
        atomic_json(out/"case_records.json", case_records)
        summary, class_metrics = summarize(case_records)
        summary.to_csv(out/"distal_summary.csv", index=False)
        class_metrics.to_csv(out/"class_summary.csv", index=False)
        overlays(out, prepared, case_records)
        manifest.update(state="complete", load_seconds=load_times,
                        peak_allocated_gib=torch.cuda.max_memory_allocated(args.device)/1024**3,
                        peak_reserved_gib=torch.cuda.max_memory_reserved(args.device)/1024**3,
                        seconds_per_image_by_condition={k:float(np.mean([r["seconds"] for r in timings if r["condition"] == k])) for k in models},
                        probability_file_count=len(case_records), actual_members={k:len(v) for k,v in models.items()})
        atomic_json(out/"manifest.json", manifest)
        if wandb_run:
            import wandb
            wandb_run.log({"runtime/timings": wandb.Table(dataframe=pd.DataFrame(timings)),
                           "reference/distal_summary": wandb.Table(dataframe=summary),
                           "reference/class_summary": wandb.Table(dataframe=class_metrics),
                           **{f"reference/{g}_best_worst_agreement": wandb.Image(str(out/f"best_worst_{g}.png")) for g in GROUPS}})
            wandb_run.summary.update({"peak_allocated_gib": manifest["peak_allocated_gib"], "actual_released_members": 7,
                                      "actual_adapted_members": 3, "teacher_patient_ancestry_verified": False,
                                      "corrected_MHI_reference_gate_met": False, "clinical_or_deployment_gate_claimed": False,
                                      "smoke_only": args.command == "smoke"})
            wandb_run.finish()
        print(json.dumps(manifest, indent=2), flush=True)
    except BaseException as exc:
        atomic_json(out/"failure.json", {"error": repr(exc), "completed_cases": len(case_records), "manifest": manifest})
        if wandb_run:
            wandb_run.finish(exit_code=1)
        raise


def summarize(records):
    summaries, classes = [], []
    for condition in sorted({r["condition"] for r in records}):
        cases = [r for r in records if r["condition"] == condition]
        confusion = np.sum([np.asarray(r["confusion"]) for r in cases], axis=0)
        for cls in range(NCLASS):
            den = confusion[cls].sum()+confusion[:, cls].sum()
            classes.append({"condition": condition, "class_index": cls, "gt_pixels": int(confusion[cls].sum()),
                            "pred_pixels": int(confusion[:, cls].sum()), "pooled_dice": 2*confusion[cls, cls]/den if den else float("nan")})
        for group in GROUPS:
            rows = [r["metrics"][group] for r in cases]
            total = {k:sum(r[k] for r in rows) for k in ("intersection", "pred_pixels", "gt_pixels", "gt_centerline_pixels", "centerline_recalled_2px", "agreement_sum_in_gt")}
            den = total["pred_pixels"]+total["gt_pixels"]
            summaries.append({"condition": condition, "group": group, "gt_present_images": sum(r["gt_present"] for r in rows),
                              "pooled_dice": 2*total["intersection"]/den if den else float("nan"),
                              "mean_dice_gt_present": float(np.mean([r["dice"] for r in rows if r["gt_present"]])) if any(r["gt_present"] for r in rows) else float("nan"),
                              "centerline_recall_2nativepixels": total["centerline_recalled_2px"]/total["gt_centerline_pixels"] if total["gt_centerline_pixels"] else float("nan"),
                              "agreement_in_gt": total["agreement_sum_in_gt"]/total["gt_pixels"] if total["gt_pixels"] else float("nan"), **total})
    return pd.DataFrame(summaries), pd.DataFrame(classes)


def overlays(out, prepared, records):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    samples = {r["sample_id"]:r for r in prepared["samples"]}
    selected = []
    for group, group_classes in GROUPS.items():
        fig, axes = plt.subplots(4, 4, figsize=(16, 15))
        row = 0
        for condition in ("released7", "adapted3"):
            eligible = [r for r in records if r["condition"] == condition and r["metrics"][group]["gt_present"]]
            eligible.sort(key=lambda r:(r["metrics"][group]["dice"], samples[r["sample_id"]]["image_id"]))
            if not eligible:
                row += 2
                continue
            for rank, record in (("worst", eligible[0]), ("best", eligible[-1])):
                with np.load(samples[record["sample_id"]]["input"]) as z:
                    image, target = z["image"], z["target"]
                with np.load(record["probability_npz"]) as z:
                    prediction, agreement = z["prediction"], z["agreement"]
                for column in range(4):
                    axes[row, column].imshow(image, cmap="gray", vmin=0, vmax=255)
                    axes[row, column].axis("off")
                axes[row, 0].set_title(f"{condition} {rank}: {record['sample_id']}\n{group} Dice {record['metrics'][group]['dice']:.3f}")
                axes[row, 1].imshow(np.ma.masked_where(~np.isin(target, group_classes), target), cmap="turbo", vmin=0, vmax=25, alpha=.8)
                axes[row, 1].set_title("ARCADE human target group")
                axes[row, 2].imshow(np.ma.masked_where(prediction == 0, prediction), cmap="turbo", vmin=0, vmax=25, alpha=.75)
                axes[row, 2].set_title("Teacher26-class mask")
                axes[row, 3].imshow(agreement, cmap="viridis", vmin=0, vmax=1, alpha=.8)
                axes[row, 3].set_title("Fraction agreeing with ensemble argmax")
                selected.append({"group": group, "condition": condition, "rank": rank, "sample_id": record["sample_id"],
                                 "dice": record["metrics"][group]["dice"], "ranking": "per-image Dice, GT-present only; image_id breaks ties"})
                row += 1
        fig.suptitle(f"{group}: same pinned ARCADE validation pairs; teacher patient ancestry unverified", fontsize=13)
        fig.tight_layout()
        fig.savefig(Path(out)/f"best_worst_{group}.png", dpi=110)
        plt.close(fig)
    atomic_json(Path(out)/"overlay_selection.json", selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "smoke", "benchmark"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--preparation")
    parser.add_argument("--adapted-root", default="../frozen/v1")
    parser.add_argument("--mask-manifest", default="integrated_mixed_cache_metadata_v2/manifest.json")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--memory-gb", type=float, default=8)
    parser.add_argument("--baseline-pid", type=int, default=2281860)
    parser.add_argument("--baseline-manifest", default="../audit_20261029/clip_raw_diagnostic_cap12/manifest.json")
    parser.add_argument("--full-benchmark-authorized", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        if not args.preparation:
            parser.error("--preparation is required")
        run(args)


if __name__ == "__main__":
    main()
