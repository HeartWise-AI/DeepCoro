"""Step 3: fine-tune EJ-FT on distal crops (distal LAD/LCX, PDA, posterolateral; --groups) (crops.py --save-clips) with mask-guided attention pooling.

Each sample is one video's crop clip for one group (dist_lad or dist_lcx) with the study's reported severity of
that segment. The last --train-blocks ViT blocks are trained; attention pooling adds log(mask fraction) to the
attention logits so the head looks at the segment but can use the surroundings. Loss: MSE on severity/100 + BCE
on >=70%. Studies with distal disease are oversampled. Per epoch, study-level Pearson r on val (mean over the
study's videos) selects the checkpoint; val and test per-video predictions of the best epoch are saved."""
import argparse, glob, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from fit_heads import labels
from tokens import MEAN, STD, load_echojepa

GROUPS = ["dist_lad", "dist_lcx"]


def index(clip_dir, videos):
    stem2uid = dict(zip(videos.FileName.map(lambda p: Path(p).name.replace(".dcm.avi", "")), videos.StudyInstanceUID))
    files = {Path(f).stem: f for f in glob.glob(f"{clip_dir}/clips/*.npz")}
    rows = []
    for stem, f in files.items():
        u = stem2uid.get(stem)
        if u is None: continue
        with np.load(f) as z: present = [g for g in GROUPS if f"{g}_clip" in z.files]
        rows += [dict(file=f, stem=stem, uid=u, group=g) for g in present]
    df = pd.DataFrame(rows); L = labels(list(df.uid.unique()))
    df["split"] = df.uid.map(L.Split); df["patient"] = df.uid.map(L.patient_id_anon)
    df["y"] = [float(np.nan_to_num(L.at[u, f"{g}_stenosis"])) for u, g in zip(df.uid, df.group)]
    return df


class Clips(Dataset):
    def __init__(self, df, train): self.df, self.train = df.reset_index(drop=True), train
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        with np.load(r.file) as z: x = torch.from_numpy(z[f"{r.group}_clip"]).float() / 255; fr = torch.from_numpy(z[f"{r.group}_frac"].astype(np.float32))
        if self.train:  # mild intensity jitter only; orientation carries anatomy
            x = (x * np.random.uniform(0.85, 1.15) + np.random.uniform(-0.05, 0.05)).clamp(0, 1)
        return x, fr, GROUPS.index(r.group), torch.tensor(r.y / 100, dtype=torch.float32)


class Model(nn.Module):
    def __init__(self, enc, train_blocks):
        super().__init__(); self.enc = enc; d = enc.embed_dim
        for p in enc.parameters(): p.requires_grad = False
        for b in enc.blocks[-train_blocks:]: [p.requires_grad_(True) for p in b.parameters()]
        if getattr(enc, "norm", None) is not None: [p.requires_grad_(True) for p in enc.norm.parameters()]
        self.q = nn.Parameter(torch.zeros(len(GROUPS), d)); self.mask_w = nn.Parameter(torch.ones(len(GROUPS)))
        self.head = nn.ModuleList([nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 2)) for _ in GROUPS])

    def forward(self, x, frac, g):
        x = (x[:, None].repeat(1, 3, 1, 1, 1) - MEAN.to(x.device)) / STD.to(x.device)
        tok = self.enc(x)  # (B,1568,D)
        logit = (tok * self.q[g][:, None]).sum(-1) / tok.shape[-1] ** 0.5 + self.mask_w[g][:, None] * torch.log(frac + 1e-3)
        pooled = (logit.softmax(-1)[..., None] * tok).sum(1)
        out = torch.stack([self.head[k](pooled[i]) for i, k in enumerate(g.tolist())])
        return out[:, 0], out[:, 1]  # severity/100, logit(>=70)


@torch.inference_mode()
def predict(model, df, dev, bs):
    model.eval(); out = []
    for x, fr, g, _ in DataLoader(Clips(df, False), batch_size=bs, num_workers=6):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, l = model(x.to(dev), fr.to(dev), g.to(dev))
        out.append(torch.stack([s.float(), l.float().sigmoid()], 1).cpu())
    p = torch.cat(out).numpy(); return df.assign(pred_sev=p[:, 0] * 100, pred_bin=p[:, 1])


def study_r(pred, L):
    res = {}
    for g in GROUPS:
        s = pred[pred.group == g].groupby("uid").pred_sev.mean().reindex(L.index).fillna(0)
        res[g] = pearsonr(L[f"{g}_stenosis"].fillna(0), s)[0]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-clips", nargs="+", default=["clip_v1_trainx"]); ap.add_argument("--train-videos", nargs="+", default=["train_extra_videos.parquet"])
    ap.add_argument("--val-clips", default="clip_v1_val"); ap.add_argument("--val-videos", default="val_videos.parquet")
    ap.add_argument("--test-clips", default="clip_v1_test"); ap.add_argument("--test-videos", default="test_videos.parquet")
    ap.add_argument("--echojepa", default="../frozen/echojepa/ej_ft_ep15_encoder.pt"); ap.add_argument("--train-blocks", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--steps-per-epoch", type=int, default=3000); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--out", default="ft_distal")
    ap.add_argument("--wandb", action="store_true"); ap.add_argument("--groups", default="dist_lad,dist_lcx"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); GROUPS[:] = a.groups.split(","); out = Path(a.out); out.mkdir(exist_ok=True); dev = a.device; torch.manual_seed(a.seed); np.random.seed(a.seed)
    tr = pd.concat([index(c, pd.read_parquet(v)) for c, v in zip(a.train_clips, a.train_videos)]); tr = tr[tr.split == "train"]  # val selects checkpoints, test is held out
    va = index(a.val_clips, pd.read_parquet(a.val_videos)); te = index(a.test_clips, pd.read_parquet(a.test_videos))
    Lva = labels(list(pd.read_parquet(a.val_videos).StudyInstanceUID.unique())); Lva = Lva[Lva.Split == "val"]
    Lte = labels(list(pd.read_parquet(a.test_videos).StudyInstanceUID.unique()))
    print("train samples", len(tr), "positive", int((tr.y > 0).sum()), "val", len(va), "test", len(te), flush=True)
    w = np.where(tr.y > 0, 0.4 / max((tr.y > 0).mean(), 1e-6), 0.6 / max((tr.y == 0).mean(), 1e-6))
    dl = DataLoader(Clips(tr, True), batch_size=a.bs, sampler=WeightedRandomSampler(w, a.steps_per_epoch * a.bs), num_workers=8, drop_last=True, persistent_workers=True)
    model = Model(load_echojepa(a.echojepa, dev), a.train_blocks).to(dev)
    enc_p = [p for p in model.enc.parameters() if p.requires_grad]; head_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": a.lr}, {"params": head_p, "lr": a.lr * 20}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 20], total_steps=a.epochs * a.steps_per_epoch, pct_start=0.1)
    run = None
    if a.wandb:
        import wandb
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step3-seg-aware", name=f"ft-distal-{a.out}", config=vars(a))
    best, t0 = -1, time.time()
    for ep in range(a.epochs):
        model.train(); tot = 0
        for i, (x, fr, g, y) in enumerate(dl):
            x, fr, g, y = x.to(dev, non_blocking=True), fr.to(dev), g.to(dev), y.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s, l = model(x, fr, g)
            loss = F.mse_loss(s.float(), y) + 0.3 * F.binary_cross_entropy_with_logits(l.float(), (y >= 0.7).float())
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item()
            if i % 200 == 0:
                print(f"ep {ep} step {i} loss {tot / (i + 1):.4f} {(time.time() - t0) / 60:.1f} min", flush=True)
                if run: run.log({"train/loss": tot / (i + 1)})
        pv = predict(model, va, dev, a.bs * 2); r = study_r(pv, Lva)
        print(f"epoch {ep} val study r", {k: round(v, 3) for k, v in r.items()}, flush=True)
        if run: run.log({f"val/r_{k}": v for k, v in r.items()} | {"epoch": ep})
        score = float(np.nan_to_num(np.mean(list(r.values())), nan=0.0))
        if score > best:
            best = score; torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("enc.") or any(k.startswith(f"enc.blocks.{j}.") for j in range(len(model.enc.blocks) - a.train_blocks, len(model.enc.blocks))) or k.startswith("enc.norm")}, out / "best.pt")
            pv.to_parquet(out / "val_video_preds.parquet"); predict(model, te, dev, a.bs * 2).to_parquet(out / "test_video_preds.parquet")
    pt = pd.read_parquet(out / "test_video_preds.parquet"); rt = study_r(pt, Lte)
    print("best val", round(best, 3), "test study r", {k: round(v, 3) for k, v in rt.items()}, flush=True)
    if run: run.summary.update({f"test/r_{k}": v for k, v in rt.items()}); run.finish()


if __name__ == "__main__":
    main()
