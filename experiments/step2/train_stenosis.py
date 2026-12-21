"""Train a binary stenosis decoder (ARCADE stenosis masks), initialised from a released Algorithm 4 member."""
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np, torch, torch.nn.functional as F, wandb
from pycocotools import mask as cmask
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune_arcade import prep, augment
from deepcoro.hub import SEGMENTATION_FILES, resolve_models
from deepcoro.models import load_state_dict
import segmentation_models_pytorch as smp
from viz import overlay, label, heat, panel

ROOT = Path("/media/data1/datasets/DeepCoro_CLIP/arcade/stenosis")


def load_split(split):
    coco = json.load(open(ROOT / split / "annotations" / f"{split}.json")); anns = {}
    for a in coco["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    imgs, gts = [], []
    for im in coco["images"]:
        g = cv2.imread(str(ROOT / split / "images" / im["file_name"]), cv2.IMREAD_GRAYSCALE); m = np.zeros(g.shape, np.uint8)
        for a in anns.get(im["id"], []):
            m[cmask.decode(cmask.merge(cmask.frPyObjects(a["segmentation"], *g.shape))) > 0] = 1
        imgs.append(g); gts.append(m)
    return np.stack(imgs), np.stack(gts)


def build(member, device):
    f = SEGMENTATION_FILES[member]; arch = Path(f).name.split("_model_")[1].split("_")[0]
    model = getattr(smp, arch)(encoder_weights=None, in_channels=3, classes=1)
    sd = load_state_dict(resolve_models(None, local_files_only=True) / f)
    own = model.state_dict(); sd = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    model.load_state_dict(sd, strict=False)  # everything except the 26-class output layer
    return model.to(device), arch


@torch.no_grad()
def evaluate(model, imgs, gts, device):
    model.eval(); probs = []
    for i in range(0, len(imgs), 8):
        x = torch.from_numpy(np.stack([prep(g) for g in imgs[i:i + 8]]))[:, None].repeat(1, 3, 1, 1).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            probs.append(model(x).float().sigmoid()[:, 0].cpu().numpy())
    p = np.concatenate(probs); pb = p > 0.5
    dice = 2 * (pb & (gts > 0)).sum() / max(pb.sum() + (gts > 0).sum(), 1)
    # Lesion-level detection: a GT lesion component counts as found if any predicted pixel overlaps it.
    hit = tot = fp = 0
    for k in range(len(gts)):
        n, cc = cv2.connectedComponents(gts[k]); tot += n - 1
        hit += sum(pb[k][cc == j].any() for j in range(1, n))
        n2, cc2 = cv2.connectedComponents(pb[k].astype(np.uint8)); fp += sum(not gts[k][cc2 == j].any() for j in range(1, n2))
    return dice, hit / max(tot, 1), fp / len(gts), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", type=int, default=0); ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--pos-weight", type=float, default=5.0); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--out", default="sten_runs")
    a = ap.parse_args(); torch.manual_seed(a.member); rng = np.random.default_rng(a.member)
    model, arch = build(a.member, a.device); out = Path(a.out) / f"m{a.member}_{arch}"; out.mkdir(parents=True, exist_ok=True)
    tr_i, tr_g = load_split("train"); va_i, va_g = load_split("val")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * (len(tr_i) // a.bs), pct_start=0.05)
    run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step3-seg-aware", name=f"stenosis-decoder-m{a.member}-{arch}",
                     job_type="train", config={**vars(a), "arch": arch, "data": "ARCADE stenosis"})
    best = -1; pw = torch.tensor(a.pos_weight, device=a.device)
    for ep in range(1, a.epochs + 1):
        model.train(); perm = rng.permutation(len(tr_i)); tot = 0; t0 = time.time()
        for b in range(len(tr_i) // a.bs):
            xs, ys = [], []
            for i in perm[b * a.bs:(b + 1) * a.bs]:
                g, m = augment(tr_i[i], tr_g[i], rng); xs.append(prep(g)); ys.append(m)
            x = torch.from_numpy(np.stack(xs))[:, None].repeat(1, 3, 1, 1).to(a.device); y = torch.from_numpy(np.stack(ys)).float().to(a.device)[:, None]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(x)
            lg = lg.float(); p = lg.sigmoid()
            loss = F.binary_cross_entropy_with_logits(lg, y, pos_weight=pw) + 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        dice, rec, fpi, p = evaluate(model, va_i, va_g, a.device)
        log = {"epoch": ep, "train/loss": tot / (b + 1), "val/dice": dice, "val/lesion_recall": rec, "val/fp_per_image": fpi, "sec_per_epoch": time.time() - t0}
        if ep % 15 == 0 or ep == a.epochs:
            log["val/overlays"] = [wandb.Image(panel([label(overlay(va_i[i], va_g[i] * 8), "manual stenosis"), label(heat(p[i]), "pred prob")])) for i in range(0, 40, 8)]
        run.log(log)
        if dice > best:
            best = dice; torch.save(model.state_dict(), out / "best.pt")
        print(f"ep{ep} loss {tot/(b+1):.3f} dice {dice:.3f} recall {rec:.3f} fp/img {fpi:.2f} best {best:.3f}", flush=True)
    run.summary["best_val_dice"] = best; run.finish()


if __name__ == "__main__":
    main()
