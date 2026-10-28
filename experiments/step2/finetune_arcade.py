"""Fine-tune one released Algorithm 4 member on ARCADE SYNTAX masks; select on val distal Dice."""
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np, torch, torch.nn.functional as F, wandb
from pycocotools import mask as cmask
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DISTAL
from deepcoro.hub import SEGMENTATION_FILES, resolve_models
from deepcoro.models import load_model
from viz import overlay, label, panel

ROOT = Path("/media/data1/datasets/DeepCoro_CLIP/arcade/syntax")


def load_split(split):
    coco = json.load(open(ROOT / split / "annotations" / f"{split}.json")); anns = {}
    for a in coco["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    imgs, gts = [], []
    for im in coco["images"]:
        g = cv2.imread(str(ROOT / split / "images" / im["file_name"]), cv2.IMREAD_GRAYSCALE)
        m = np.zeros(g.shape, np.uint8)
        for a in sorted(anns.get(im["id"], []), key=lambda a: -a["area"]):
            m[cmask.decode(cmask.merge(cmask.frPyObjects(a["segmentation"], *g.shape))) > 0] = a["category_id"]
        m[m == 26] = 0  # model has 26 channels (0..25); ARCADE syntax has no stenosis masks anyway
        imgs.append(g); gts.append(m)
    return np.stack(imgs), np.stack(gts)


def prep(g):
    """Same as deepcoro.preprocessing.process_image: CLAHE then min-max to [0,1]."""
    e = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g).astype(np.float32)
    lo, hi = e.min(), e.max()
    return (e - lo) / (hi - lo) if hi > lo else np.zeros_like(e)


def augment(g, m, rng):
    h, w = g.shape
    ang, sc = rng.uniform(-15, 15), rng.uniform(0.85, 1.15)
    M = cv2.getRotationMatrix2D((w / 2 + rng.uniform(-20, 20), h / 2 + rng.uniform(-20, 20)), ang, sc)
    g = cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    m = cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    gamma = rng.uniform(0.7, 1.4)
    g = np.clip(255 * (g / 255.0) ** gamma * rng.uniform(0.85, 1.15) + rng.normal(0, 4, g.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        g = cv2.GaussianBlur(g, (3, 3), rng.uniform(0.3, 1.0))
    return g, m


def soft_dice_loss(logits, target, weights):
    p = logits.softmax(1); oh = F.one_hot(target, 26).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((0, 2, 3)); den = (p + oh).sum((0, 2, 3))
    present = oh.sum((0, 2, 3)) > 0
    d = 1 - (2 * inter + 1) / (den + 1)
    return (d * weights)[present].sum() / weights[present].sum()


@torch.no_grad()
def evaluate(model, imgs, gts, device):
    model.eval(); inter = np.zeros(26); s = np.zeros(26); preds = []
    for i in range(0, len(imgs), 8):
        x = torch.from_numpy(np.stack([prep(g) for g in imgs[i:i + 8]]))[:, None].repeat(1, 3, 1, 1).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(x).float().argmax(1).cpu().numpy()
        preds.append(p); g = gts[i:i + 8]
        for c in range(26):
            inter[c] += ((p == c) & (g == c)).sum(); s[c] += (p == c).sum() + (g == c).sum()
    dice = 2 * inter / np.maximum(s, 1)
    return dice, np.concatenate(preds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", type=int, default=0); ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--distal-weight", type=float, default=3.0); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default="ft_runs"); ap.add_argument("--extra-train", default=None,
                    help="npz with imgs/gts to add to ARCADE train (e.g. filtered MHI pseudo-labels)")
    a = ap.parse_args()
    torch.manual_seed(a.member); rng = np.random.default_rng(a.member)
    ckpt = SEGMENTATION_FILES[a.member]; arch = Path(ckpt).name.split("_model_")[1].split("_")[0]
    out = Path(a.out) / f"m{a.member}_{arch}"; out.mkdir(parents=True, exist_ok=True)
    tr_i, tr_g = load_split("train"); va_i, va_g = load_split("val")
    if a.extra_train:
        z = np.load(a.extra_train); tr_i = np.concatenate([tr_i, z["imgs"]]); tr_g = np.concatenate([tr_g, z["gts"]])
    model = load_model(resolve_models(None, local_files_only=True) / ckpt, a.device).train()
    w = torch.ones(26, device=a.device); w[0] = 0.5
    for c in DISTAL.values(): w[c] = a.distal_weight
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(tr_i) // a.bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
    run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step2-pseudolabels",
                     name=f"ft-arcade-m{a.member}-{arch}", job_type="finetune", config={**vars(a), "arch": arch, "init": ckpt, "n_train": len(tr_i)})
    d0, _ = evaluate(model, va_i, va_g, a.device)
    run.log({"epoch": 0, **{f"val/dice_{k}": d0[c] for k, c in DISTAL.items()}, "val/distal_mean": np.mean([d0[c] for c in DISTAL.values()])})
    best = np.mean([d0[c] for c in DISTAL.values()]); torch.save(model.state_dict(), out / "best.pt")
    print(f"init val distal {best:.3f}", {k: round(d0[c], 3) for k, c in DISTAL.items()}, flush=True)
    for ep in range(1, a.epochs + 1):
        model.train(); perm = rng.permutation(len(tr_i)); t0 = time.time(); tot = 0
        for b in range(len(tr_i) // a.bs):
            idx = perm[b * a.bs:(b + 1) * a.bs]; xs, ys = [], []
            for i in idx:
                g, m = augment(tr_i[i], tr_g[i], rng); xs.append(prep(g)); ys.append(m)
            x = torch.from_numpy(np.stack(xs))[:, None].repeat(1, 3, 1, 1).to(a.device)
            y = torch.from_numpy(np.stack(ys)).long().to(a.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            logits = logits.float()
            loss = F.cross_entropy(logits, y, weight=w) + soft_dice_loss(logits, y, w)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        d, preds = evaluate(model, va_i, va_g, a.device)
        dm = np.mean([d[c] for c in DISTAL.values()]); fg = np.nanmean(d[1:])
        log = {"epoch": ep, "train/loss": tot / (b + 1), "val/distal_mean": dm, "val/fg_mean_dice": fg,
               **{f"val/dice_{k}": d[c] for k, c in DISTAL.items()}, "sec_per_epoch": time.time() - t0}
        if ep % 10 == 0 or ep == a.epochs:
            log["val/overlays"] = [wandb.Image(panel([label(overlay(va_i[i], va_g[i]), "manual"), label(overlay(va_i[i], preds[i].astype(np.uint8)), f"ep{ep}")]))
                                   for i in range(0, 40, 8)]
        run.log(log)
        if dm > best:
            best = dm; torch.save(model.state_dict(), out / "best.pt")
        print(f"ep{ep} loss {tot/(b+1):.3f} distal {dm:.3f} fg {fg:.3f} best {best:.3f}", {k: round(d[c], 3) for k, c in DISTAL.items()}, flush=True)
    run.summary["best_val_distal_mean"] = best; run.finish()


if __name__ == "__main__":
    main()
