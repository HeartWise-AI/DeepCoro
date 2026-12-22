"""Train the integrated mask decoder from cached frozen spatial EJ tokens.

This is a real decoder experiment, not a distal-stenosis result. The encoder
fingerprints are checked when it is attached to the integrated study model.
Only validation Dice selects the checkpoint; test evaluation is an explicit
separate command after selection.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from integrated_data import CachedMasks
from integrated_model import DISTAL_CLASSES, N_CLASSES, SEGMENT_CLASSES, TokenMaskDecoder, _tracked_boxes, segmentation_loss


def collate_masks(batch):
    result = {k: torch.stack([b[k] for b in batch]) for k in ("frames", "target", "tokens")}
    result["sample_id"] = [b["sample_id"] for b in batch]
    result["hard_weight"] = torch.stack([b["agreement"] for b in batch])
    if any(b["teacher_prob"].numel() for b in batch):
        shape = next(b["teacher_prob"].shape for b in batch if b["teacher_prob"].numel())
        # Zero agreement excludes samples with no actual soft teacher from KL.
        # The zero placeholders are never treated as soft labels.
        result["teacher_prob"] = torch.stack([b["teacher_prob"] if b["teacher_prob"].numel() else torch.zeros(shape) for b in batch])
        result["agreement"] = torch.stack([b["agreement"] if b["teacher_prob"].numel() else torch.zeros_like(b["agreement"]) for b in batch])
    else:
        result["teacher_prob"] = None
        result["agreement"] = None
    return result


def amp(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if str(device).startswith("cuda") else nullcontext()


def run_decoder(model, batch, device):
    frames, tokens = batch["frames"].to(device), batch["tokens"].to(device)
    h, w = frames.shape[-2:]
    with amp(device):
        return model(tokens, frames, (1, h // 16, w // 16))


def crop_agreement(pred: np.ndarray, target: np.ndarray):
    result = {}
    for name in ("dist_lad", "dist_lcx", "pda", "posterolateral"):
        gt = np.isin(target, SEGMENT_CLASSES[name])
        if not gt.any():
            continue
        pm = np.isin(pred, SEGMENT_CLASSES[name])
        # Repeating a still-image mask only makes the common tracking policy
        # applicable. It does not establish temporal consistency on video.
        boxes = _tracked_boxes(np.repeat(pm[None], 16, axis=0), target.shape, min_pixels=20)
        if boxes is None:
            result[name] = (0.0, 1)
        else:
            y, x, h, w = boxes[0]
            inside = np.zeros_like(gt)
            inside[max(0, int(y)):min(gt.shape[0], int(np.ceil(y+h))),
                   max(0, int(x)):min(gt.shape[1], int(np.ceil(x+w)))] = True
            result[name] = (float((gt & inside).sum() / gt.sum()), 0)
    return result


@torch.inference_mode()
def evaluate(model, dl, device, crop_metrics=False):
    model.eval()
    confusion = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    examples = []
    crop_stats = {}
    for batch in dl:
        pred = run_decoder(model, batch, device).float().argmax(2).cpu().numpy()
        gt = batch["target"].numpy()
        image = batch["frames"].numpy()
        valid = gt >= 0
        confusion += np.bincount((gt[valid] * N_CLASSES + pred[valid]).ravel(), minlength=N_CLASSES**2).reshape(N_CLASSES, N_CLASSES)
        if len(examples) < 8:
            for i in range(min(len(pred), 8-len(examples))):
                examples.append((image[i, 0], gt[i, 0], pred[i, 0], batch["sample_id"][i]))
        if crop_metrics:
            for p, y in zip(pred[:, 0], gt[:, 0]):
                for group, values in crop_agreement(p, y).items():
                    crop_stats.setdefault(group, []).append(values)
    tp = confusion.diagonal()
    den = confusion.sum(0) + confusion.sum(1)
    support = confusion.sum(1)
    dice = np.divide(2 * tp, den, out=np.full(N_CLASSES, np.nan), where=den > 0)
    present_distal = [i for i in DISTAL_CLASSES if support[i] > 0]
    metrics = {
        "distal_mean_dice": float(np.nanmean(dice[present_distal])) if present_distal else float("nan"),
        "foreground_mean_dice": float(np.nanmean(dice[1:][support[1:] > 0])),
    }
    for name in ("dist_lad", "dist_lcx", "pda", "posterolateral"):
        cls = list(SEGMENT_CLASSES[name])
        union_intersection = confusion[np.ix_(cls, cls)].sum()
        union_denominator = confusion[cls, :].sum() + confusion[:, cls].sum()
        metrics[f"dice_{name}"] = float(2 * union_intersection / union_denominator) if union_denominator else float("nan")
    for group, items in crop_stats.items():
        metrics[f"crop_recall_{group}"] = float(np.mean([x[0] for x in items]))
        metrics[f"crop_missing_{group}"] = float(np.mean([x[1] for x in items]))
        metrics[f"crop_support_{group}"] = len(items)
    return metrics, dice, support, examples


def save_overlays(examples, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(examples), 3, figsize=(9, 3 * len(examples)), squeeze=False)
    cmap = plt.get_cmap("turbo", N_CLASSES)
    for row, (image, target, pred, sample_id) in zip(axes, examples):
        for ax, mask, title in zip(row, (None, target, pred), (sample_id, "ARCADE label", "Integrated decoder")):
            ax.imshow(image, cmap="gray", vmin=0, vmax=1)
            if mask is not None:
                ax.imshow(np.ma.masked_where(mask <= 0, mask), cmap=cmap, vmin=0, vmax=N_CLASSES-1, alpha=.7)
            ax.set_title(title, fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=125)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--distal-weight", type=float, default=3)
    p.add_argument("--distill-weight", type=float, default=1)
    p.add_argument("--cldice-weight", type=float, default=.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--memory-gb", type=float, default=8)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--val-limit", type=int, default=0)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--evaluate", choices=("val", "test"), help="Evaluate selected checkpoint; no training")
    p.add_argument("--checkpoint", help="Decoder checkpoint for --evaluate or continuation")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    from integrated_cache import memory_limit
    memory_limit(a.device, a.memory_gb)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    va = CachedMasks(a.manifest, a.evaluate or "val", limit=a.val_limit)
    dlva = DataLoader(va, batch_size=a.batch_size, num_workers=a.workers, collate_fn=collate_masks)
    sample = va[0]
    model = TokenMaskDecoder(sample["tokens"].shape[-1], a.width).to(a.device)
    if a.checkpoint:
        ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
        if ckpt["decoder_width"] != a.width:
            raise ValueError("--width disagrees with checkpoint")
        for key in ("base_encoder_sha256", "encoder_init_sha256", "resolution", "temporal_mode"):
            if ckpt["cache_metadata"].get(key) != va.metadata.get(key):
                raise ValueError(f"Checkpoint/cache lineage mismatch: {key}")
        model.load_state_dict(ckpt["decoder"], strict=True)
    if a.evaluate and not a.checkpoint:
        raise ValueError("--evaluate requires a selected --checkpoint")
    run = None
    if a.wandb:
        import wandb
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step3-seg-aware",
                         name=out.name, job_type="integrated-decoder", config=vars(a) | {"cache_metadata": {k: v for k, v in va.metadata.items() if k != "samples"}})
        (out / "wandb_url.txt").write_text(run.url + "\n")
    if not a.evaluate:
        tr = CachedMasks(a.manifest, "train", augment=True, limit=a.train_limit)
        dl = DataLoader(tr, batch_size=a.batch_size, shuffle=True, num_workers=a.workers,
                        collate_fn=collate_masks, persistent_workers=a.workers > 0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(a.epochs, 1))
        class_weights = torch.ones(N_CLASSES, device=a.device)
        class_weights[0] = 0.15
        class_weights[list(DISTAL_CLASSES)] = a.distal_weight
        history, best = [], -float("inf")
        for ep in range(a.epochs):
            model.train()
            total, parts, start = 0.0, {}, time.monotonic()
            for batch in dl:
                logits = run_decoder(model, batch, a.device)
                q = batch["teacher_prob"]
                ag = batch["agreement"]
                loss, component = segmentation_loss(
                    logits, batch["target"].to(a.device), class_weights,
                    q.to(a.device) if q is not None else None,
                    ag.to(a.device) if ag is not None else None, a.distill_weight,
                    hard_weight=batch["hard_weight"].to(a.device), cldice_weight=a.cldice_weight,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                optimizer.step()
                total += float(loss.detach())
                for k, v in component.items():
                    parts[k] = parts.get(k, 0.0) + v
            scheduler.step()
            metrics, dice, support, examples = evaluate(model, dlva, a.device)
            log = {"epoch": ep, "train/loss": total / len(dl),
                   **{f"train/{k}": v / len(dl) for k, v in parts.items()},
                   **{f"val/{k}": v for k, v in metrics.items()},
                   **{f"val/dice_class_{i}": float(dice[i]) for i in range(N_CLASSES) if support[i]},
                   "seconds": time.monotonic() - start}
            history.append(log)
            pd.DataFrame(history).to_csv(out / "history.csv", index=False)
            if metrics["distal_mean_dice"] > best:
                best = metrics["distal_mean_dice"]
                torch.save({"decoder": model.state_dict(), "decoder_width": a.width,
                            "embed_dim": sample["tokens"].shape[-1], "epoch": ep,
                            "best_val_distal_dice": best, "args": vars(a),
                            "cache_metadata": {k: v for k, v in va.metadata.items() if k != "samples"}}, out / "best.pt")
                save_overlays(examples, out / "mask_overlays.png")
            if run:
                wandb_log = dict(log)
                if ep == 0 or (ep + 1) % 5 == 0:
                    import wandb
                    wandb_log["val/mask_overlays"] = wandb.Image(str(out / "mask_overlays.png"))
                run.log(wandb_log)
            print(json.dumps({"epoch": ep, "loss": total / len(dl), **metrics,
                              "best": best, "seconds": log["seconds"]}), flush=True)
        selected = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(selected["decoder"])
    metrics, dice, support, examples = evaluate(model, dlva, a.device, crop_metrics=True)
    split = a.evaluate or "val"
    pd.DataFrame({"class": range(N_CLASSES), "dice": dice, "label_pixels": support}).to_csv(out / f"{split}_dice.csv", index=False)
    (out / f"{split}_metrics.json").write_text(json.dumps(metrics, indent=2))
    save_overlays(examples, out / f"{split}_mask_overlays.png")
    if run:
        import wandb
        run.log({f"{split}/{k}": v for k, v in metrics.items()} | {f"{split}/final_overlays": wandb.Image(str(out / f"{split}_mask_overlays.png"))})
        run.summary.update({f"{split}/{k}": v for k, v in metrics.items()})
        run.finish()
    print(json.dumps({"split": split, **metrics}), flush=True)


if __name__ == "__main__":
    main()
