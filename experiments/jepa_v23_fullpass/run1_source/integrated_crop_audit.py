"""Compare individual decoder candidates against an offline teacher on MHI val.

This is a teacher-proxy crop/localisation audit, not a manual-reference Dice
gate or stenosis/physiology evaluation. Candidates share the exact same frozen
trunk and raw uniformly sampled clip; their masks are never averaged. External
teachers run only to create the reference after the student's input is fixed.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from integrated_cache import memory_limit
from integrated_data import load_video_clip, sha256_file
from integrated_model import ALL_SEGMENTS, SEGMENT_CLASSES, TokenMaskDecoder, _tracked_boxes
from integrated_study import load_model, study_rows

GROUPS = ("dist_lad", "dist_lcx", "pda", "posterolateral")


def amp(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if str(device).startswith("cuda") else nullcontext()


def mean_box_iou(a, b):
    lo = np.maximum(a[:, :2], b[:, :2])
    hi = np.minimum(a[:, :2]+a[:, 2:], b[:, :2]+b[:, 2:])
    inter = np.maximum(hi-lo, 0).prod(1)
    union = a[:, 2:].prod(1)+b[:, 2:].prod(1)-inter
    return float(np.mean(inter/np.maximum(union, 1e-9)))


def crop_target_recall(boxes, target):
    covered = 0
    for box, frame in zip(boxes, target):
        y, x, h, w = box
        y0, x0 = max(0, int(y)), max(0, int(x))
        y1, x1 = min(frame.shape[0], int(np.ceil(y+h))), min(frame.shape[1], int(np.ceil(x+w)))
        covered += int(frame[y0:y1, x0:x1].sum())
    return covered/max(int(target.sum()), 1)


@torch.inference_mode()
def teacher_masks(members, frames, device, batch_size=2):
    from extract import to_batch
    labels, agreements = [], []
    h, w = frames.shape[-2:]
    for lo in range(0, len(frames), batch_size):
        with amp(device):
            x = to_batch(frames[lo:lo+batch_size], device)
            member_logits = torch.stack([m(x).float()[..., :h, :w] for m in members])
            target = member_logits.mean(0).argmax(1)
            agree = (member_logits.argmax(2) == target[None]).float().mean(0)
        labels.append(target.byte().cpu().numpy())
        agreements.append(agree.cpu().numpy())
    return np.concatenate(labels), np.concatenate(agreements)


def save_panel(examples, path, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(examples), 3+len(names), figsize=(3*(3+len(names)), 3*len(examples)), squeeze=False)
    for row, item in zip(axes, examples):
        frame, teacher, agreement, predictions, uid = item
        masks = [None, teacher]+[predictions[n] for n in names]+[None]
        titles = [uid, "Offline teacher proxy"]+list(names)+["Teacher agreement"]
        for j, (ax, mask, title) in enumerate(zip(row, masks, titles)):
            ax.imshow(frame, cmap="gray")
            if mask is not None:
                ax.imshow(np.ma.masked_where(mask == 0, mask), cmap="turbo", vmin=0, vmax=25, alpha=.7)
            if j == len(row)-1:
                ax.imshow(agreement, cmap="magma", vmin=0, vmax=1, alpha=.8)
            ax.set_title(title, fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=125)
    plt.close(fig)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", default="integrated_bundle_v1/model.pt")
    p.add_argument("--decoder", action="append", required=True, help="name=decoder_checkpoint; repeat per candidate")
    p.add_argument("--videos", default="val_videos.parquet")
    p.add_argument("--out", default="integrated_crop_audit_v1")
    p.add_argument("--limit", type=int, default=30)
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--teacher-dir", default="../frozen/v1")
    p.add_argument("--device", default="cuda:3")
    p.add_argument("--memory-gb", type=float, default=8)
    p.add_argument("--wait-for-complete", type=float, default=0,
                   help="Background-worker wait budget for each decoder's final val_metrics.json")
    p.add_argument("--wandb", action="store_true")
    a = p.parse_args()
    if a.wait_for_complete:
        deadline = time.monotonic()+a.wait_for_complete
        for item in a.decoder:
            marker = Path(item.split("=", 1)[1]).parent / "val_metrics.json"
            while not marker.exists():
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Decoder training did not complete: {marker}")
                time.sleep(5)
    torch.set_num_threads(4)
    memory_limit(a.device, a.memory_gb)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, lineage, _ = load_model(SimpleNamespace(checkpoint=a.bundle, train_blocks=0, device=a.device))
    if lineage.get("study_severity_loss"):
        raise ValueError("This comparison expects the unadapted common-trunk bundle")
    model.eval()
    decoders, hashes = {}, {}
    for item in a.decoder:
        name, path = item.split("=", 1)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        meta = ckpt["cache_metadata"]
        if meta["base_encoder_sha256"] != lineage["base_encoder_sha256"] or meta.get("encoder_init_sha256") != lineage["mil_init_sha256"]:
            raise ValueError("Decoder candidates do not share the supplied trunk")
        decoder = TokenMaskDecoder(ckpt["embed_dim"], ckpt["decoder_width"])
        decoder.load_state_dict(ckpt["decoder"], strict=True)
        decoders[name] = decoder.to(a.device).eval()
        hashes[name] = {"path": str(Path(path).resolve()), "sha256": sha256_file(path)}
    from extract import load_members
    teachers = load_members([0, 1, 2], a.teacher_dir, a.device)
    population = study_rows([a.videos], "val", ALL_SEGMENTS)
    selected = population.sample(n=min(a.limit, len(population)), random_state=a.seed)
    teacher_hashes = [{"path": str(f.resolve()), "sha256": sha256_file(f)}
                      for k in (0, 1, 2) for f in sorted(Path(a.teacher_dir).glob(f"m{k}_*/best.pt"))]
    metadata = {"scope": "MHI validation teacher-proxy mask/crop audit; no manual reference or target claims",
                "study_selection": "outcome-blind random studies, first filename-sorted video per study",
                "seed": a.seed, "n_studies": len(selected), "bundle_sha256": sha256_file(a.bundle),
                "decoders": hashes, "teachers": teacher_hashes, "no_test_used": True}
    run = None
    if a.wandb:
        import wandb
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step3-seg-aware", name=out.name,
                         job_type="teacher-proxy-crop-audit", config=vars(a) | metadata)
        (out / "wandb_url.txt").write_text(run.url+"\n")
    rows, examples, provenance, start = [], [], [], time.monotonic()
    for i, record in enumerate(selected.itertuples()):
        path = sorted(record.files)[0]
        clip, video_meta = load_video_clip(path, return_metadata=True)
        provenance.append({"uid": record.uid, "patient": record.patient_id_anon, **video_meta})
        full = F.interpolate(clip[:, None].to(a.device), (224, 224), mode="bilinear", align_corners=False)[:, 0][None]
        with amp(a.device):
            tokens = model.encode(full)
            predicted = {name: decoder(tokens, full, (8, 14, 14)).argmax(2)[0].byte().cpu().numpy()
                         for name, decoder in decoders.items()}
        native = (clip*255).round().byte().numpy()
        target, agree = teacher_masks(teachers, native, a.device)
        small = np.stack([cv2.resize(x, (224, 224), interpolation=cv2.INTER_NEAREST) for x in target])
        h, w = target.shape[-2:]
        for name, pred in predicted.items():
            for group in GROUPS:
                gt, pm = np.isin(small, SEGMENT_CLASSES[group]), np.isin(pred, SEGMENT_CLASSES[group])
                native_gt = np.isin(target, SEGMENT_CLASSES[group])
                intersection = int((gt & pm).sum())
                denominator = int(gt.sum()+pm.sum())
                reference_box = _tracked_boxes(native_gt, (h, w), min_pixels=200)
                own_box = _tracked_boxes(pm, (h, w), min_pixels=200)
                item = {"candidate": name, "uid": record.uid, "patient": record.patient_id_anon, "group": group,
                        "target_pixels": int(gt.sum()), "predicted_pixels": int(pm.sum()), "intersection": intersection,
                        "dice": 2*intersection/denominator if denominator else np.nan,
                        "teacher_crop_present": reference_box is not None, "own_crop_present": own_box is not None,
                        "crop_box_iou": np.nan, "crop_target_recall": np.nan}
                if reference_box is not None:
                    item["crop_box_iou"] = mean_box_iou(own_box, reference_box) if own_box is not None else 0.
                    item["crop_target_recall"] = crop_target_recall(own_box, native_gt) if own_box is not None else 0.
                rows.append(item)
        if len(examples) < 4:
            frame = 8
            examples.append((native[frame], target[frame], agree[frame],
                             {name: cv2.resize(pred[frame], (w, h), interpolation=cv2.INTER_NEAREST) for name, pred in predicted.items()},
                             str(record.uid)))
        if (i+1) % 5 == 0:
            print(f"audited {i+1}/{len(selected)} studies, {(time.monotonic()-start)/(i+1):.2f} s/study", flush=True)
    detail = pd.DataFrame(rows)
    summary = []
    for (candidate, group), d in detail.groupby(["candidate", "group"]):
        present = d[d.teacher_crop_present]
        summary.append({"candidate": candidate, "group": group, "n_videos": len(d), "teacher_crop_n": len(present),
                        "global_dice_vs_teacher": 2*d.intersection.sum()/max(d.target_pixels.sum()+d.predicted_pixels.sum(), 1),
                        "mean_dice_teacher_present": float(d.loc[d.target_pixels > 0, "dice"].mean()),
                        "crop_box_iou": float(present.crop_box_iou.mean()), "crop_target_recall": float(present.crop_target_recall.mean()),
                        "missing_crop_rate": float((~present.own_crop_present).mean()),
                        "false_crop_rate_teacher_absent": float(d.loc[~d.teacher_crop_present, "own_crop_present"].mean())})
    summary = pd.DataFrame(summary)
    detail.to_csv(out / "video_metrics.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    save_panel(examples, out / "teacher_student_masks.png", list(decoders))
    metadata.update({"seconds": time.monotonic()-start, "peak_cuda_allocated_gb": torch.cuda.max_memory_allocated(a.device)/1024**3,
                     "video_provenance": provenance})
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2))
    print(summary.to_string(index=False), flush=True)
    if run:
        import wandb
        run.log({"proxy_metrics": wandb.Table(dataframe=summary), "mask_comparison": wandb.Image(str(out / "teacher_student_masks.png")),
                 "target_gates_claimed": False})
        run.finish()


if __name__ == "__main__":
    main()
