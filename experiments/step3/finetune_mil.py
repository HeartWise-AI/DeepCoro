"""Step 3: study-level multiple-instance fine-tuning on distal crops (SegmentMIL-style).

finetune_distal.py trains each video's crop against the study's reported severity, although many views show the
segment foreshortened or overlapped. Here a bag is all crops of one study for one segment group (up to --k, the
largest mask mass first); each crop is encoded and mask-pooled as in finetune_distal.Model, the crop features are
pooled by gated attention across videos, and the loss is on the study label. Warm start from a finetune_distal
checkpoint (--init). Writes one prediction row per (study, group) in the finetune_distal format, so ft_stack.py
takes the output directory unchanged."""
import argparse, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import finetune_distal as fd
from fit_heads import labels
from tokens import MEAN, STD, load_echojepa


def bags(df):
    out = []
    for (u, g), d in df.groupby(["uid", "group"]):
        out.append(dict(uid=u, group=g, y=d.y.iloc[0], files=list(d.file), split=d.split.iloc[0]))
    return pd.DataFrame(out)


class Bags(Dataset):
    def __init__(self, b, k, train): self.b, self.k, self.train = b.reset_index(drop=True), k, train
    def __len__(self): return len(self.b)
    def __getitem__(self, i):
        r = self.b.iloc[i]; files = list(r.files)
        if self.train: np.random.shuffle(files)
        xs, frs = [], []
        for f in files:
            with np.load(f) as z: frac = z[f"{r.group}_frac"].astype(np.float32); xs.append((f, frac.sum())); frs.append(frac)
        order = np.argsort([-m for _, m in xs]) if not self.train else np.arange(len(xs))
        order = order[: self.k]; X = torch.zeros(self.k, 16, 224, 224); FR = torch.zeros(self.k, frs[0].shape[0]); M = torch.zeros(self.k, dtype=torch.bool)
        for j, o in enumerate(order):
            with np.load(xs[o][0]) as z: x = torch.from_numpy(z[f"{r.group}_clip"]).float() / 255
            if self.train: x = (x * np.random.uniform(0.85, 1.15) + np.random.uniform(-0.05, 0.05)).clamp(0, 1)
            X[j], FR[j], M[j] = x, torch.from_numpy(frs[o]), True
        return X, FR, M, fd.GROUPS.index(r.group), torch.tensor(r.y / 100, dtype=torch.float32)


class MIL(fd.Model):
    def __init__(self, enc, train_blocks):
        super().__init__(enc, train_blocks); d = enc.embed_dim
        self.att_v = nn.Linear(d, 128); self.att_u = nn.Linear(d, 128); self.att_w = nn.Linear(128, 1)

    def forward(self, X, FR, M, g):
        B, K = M.shape; gk = g[:, None].expand(B, K)[M]
        x = (X[M][:, None].repeat(1, 3, 1, 1, 1) - MEAN.to(X.device)) / STD.to(X.device)
        tok = self.enc(x); fr = FR[M]
        logit = (tok * self.q[gk][:, None]).sum(-1) / tok.shape[-1] ** 0.5 + self.mask_w[gk][:, None] * torch.log(fr + 1e-3)
        feat = (logit.softmax(-1)[..., None] * tok).sum(1)  # (n_valid, D)
        full = feat.new_zeros(B, K, feat.shape[-1]); full[M] = feat
        a = self.att_w(torch.tanh(self.att_v(full)) * torch.sigmoid(self.att_u(full)))[..., 0].float().masked_fill(~M, -1e4).softmax(-1)
        pooled = (a[..., None].to(full.dtype) * full).sum(1)
        out = torch.stack([self.head[k](pooled[i]) for i, k in enumerate(g.tolist())])
        return out[:, 0], out[:, 1]


@torch.inference_mode()
def predict(model, b, k, dev, bs):
    model.eval(); out = []
    for X, FR, M, g, _ in DataLoader(Bags(b, k, False), batch_size=bs, num_workers=6):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, l = model(X.to(dev), FR.to(dev), M.to(dev), g.to(dev))
        out.append(torch.stack([s.float(), l.float().sigmoid()], 1).cpu())
    p = torch.cat(out).numpy(); return b[["uid", "group"]].assign(pred_sev=p[:, 0] * 100, pred_bin=p[:, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-clips", nargs="+", default=["clip_v2_trainx", "clip_v2_trainy"]); ap.add_argument("--train-videos", nargs="+", default=["train_extra_videos.parquet", "train_y_videos.parquet"])
    ap.add_argument("--val-clips", default="clip_v2_val"); ap.add_argument("--val-videos", default="val_videos.parquet")
    ap.add_argument("--test-clips", default="clip_v2_test"); ap.add_argument("--test-videos", default="test_videos.parquet")
    ap.add_argument("--echojepa", default="../frozen/echojepa/ej_ft_ep15_encoder.pt"); ap.add_argument("--init", default="ft_v2_b6/best.pt")
    ap.add_argument("--train-blocks", type=int, default=6); ap.add_argument("--k", type=int, default=4); ap.add_argument("--k-eval", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--bs", type=int, default=2); ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps-per-epoch", type=int, default=3000); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--out", default="ft_mil")
    ap.add_argument("--groups", default="dist_lad,dist_lcx,pda,posterolateral"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args(); fd.GROUPS[:] = a.groups.split(","); out = Path(a.out); out.mkdir(exist_ok=True); dev = a.device; torch.manual_seed(a.seed); np.random.seed(a.seed)
    tr = pd.concat([fd.index(c, pd.read_parquet(v)) for c, v in zip(a.train_clips, a.train_videos)]); tr = bags(tr[tr.split == "train"])
    va = bags(fd.index(a.val_clips, pd.read_parquet(a.val_videos))); te = bags(fd.index(a.test_clips, pd.read_parquet(a.test_videos)))
    Lva = labels(list(pd.read_parquet(a.val_videos).StudyInstanceUID.unique())); Lva = Lva[Lva.Split == "val"]
    Lte = labels(list(pd.read_parquet(a.test_videos).StudyInstanceUID.unique()))
    print("train bags", len(tr), "positive", int((tr.y > 0).sum()), "val", len(va), "test", len(te), flush=True)
    w = np.where(tr.y > 0, 0.4 / max((tr.y > 0).mean(), 1e-6), 0.6 / max((tr.y == 0).mean(), 1e-6))
    dl = DataLoader(Bags(tr, a.k, True), batch_size=a.bs, sampler=WeightedRandomSampler(w, a.steps_per_epoch * a.bs), num_workers=8, drop_last=True, persistent_workers=True)
    model = MIL(load_echojepa(a.echojepa, dev), a.train_blocks).to(dev)
    if a.init:
        miss = model.load_state_dict(torch.load(a.init, map_location=dev), strict=False); print("init", a.init, "new params", [m for m in miss.missing_keys if not m.startswith("enc.")], flush=True)
    enc_p = [p for p in model.enc.parameters() if p.requires_grad]; head_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": a.lr}, {"params": head_p, "lr": a.lr * 20}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 20], total_steps=a.epochs * a.steps_per_epoch, pct_start=0.1)
    run = None
    if a.wandb:
        import wandb
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step3-seg-aware", name=f"ft-mil-{a.out}", config=vars(a))
    pv = predict(model, va, dev=dev, k=a.k_eval, bs=2); print("warm start val study r", {k: round(v, 3) for k, v in fd.study_r(pv, Lva).items()}, flush=True)
    best, t0 = -1, time.time()
    for ep in range(a.epochs):
        model.train(); tot = 0
        for i, (X, FR, M, g, y) in enumerate(dl):
            X, FR, M, g, y = X.to(dev, non_blocking=True), FR.to(dev), M.to(dev), g.to(dev), y.to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s, l = model(X, FR, M, g)
            loss = F.mse_loss(s.float(), y) + 0.3 * F.binary_cross_entropy_with_logits(l.float(), (y >= 0.7).float())
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item()
            if i % 200 == 0:
                print(f"ep {ep} step {i} loss {tot / (i + 1):.4f} {(time.time() - t0) / 60:.1f} min", flush=True)
                if run: run.log({"train/loss": tot / (i + 1)})
        pv = predict(model, va, a.k_eval, dev, 2); r = fd.study_r(pv, Lva)
        print(f"epoch {ep} val study r", {k: round(v, 3) for k, v in r.items()}, flush=True)
        if run: run.log({f"val/r_{k}": v for k, v in r.items()} | {"epoch": ep})
        score = float(np.nan_to_num(np.mean(list(r.values())), nan=0.0))
        if score > best:
            best = score; pv.to_parquet(out / "val_video_preds.parquet"); predict(model, te, a.k_eval, dev, 2).to_parquet(out / "test_video_preds.parquet")
    rt = fd.study_r(pd.read_parquet(out / "test_video_preds.parquet"), Lte)
    print("best val", round(best, 3), "test study r", {k: round(v, 3) for k, v in rt.items()}, flush=True)
    if run: run.summary.update({f"test/r_{k}": v for k, v in rt.items()}); run.finish()


if __name__ == "__main__":
    main()
