"""Step 3: two-pass study-level model: full-view instances + crop instances in one attention bag.

finetune_mil.py only sees studies that have a crop for the segment; 17-40% of studies have none and get no image
prediction. Here every study gets a bag per segment group with two kinds of instance:
  - full view (pass 1): per video, the segment's mask-pooled tokens of the whole 224 px clip (tokens.py cache, frozen
    EJ-FT; our model shares its first 18 blocks with it), the clip's mean token and the log mask mass, projected to D;
  - crop (pass 2): the native-resolution crop encoded by the fine-tuned blocks as in finetune_mil.py.
Gated attention pools both kinds together (a learned type embedding tells them apart). Warm start from a
finetune_distal checkpoint. Predictions are written per (study, group) in the finetune_distal format."""
import argparse, glob, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import finetune_distal as fd
from crops import GROUPS as CLS
from finetune_mil import MIL
from fit_heads import labels, thr
from sklearn.metrics import roc_auc_score
from tokens import MEAN, STD, load_echojepa

KV = 12  # full-view instances per bag
CROP_RES = 224  # crop clip size (--crop-res)


def build(tok_dirs, clip_dirs, video_files, split=None):
    vids = pd.concat([pd.read_parquet(v) for v in video_files]).drop_duplicates("FileName")
    stem = vids.FileName.map(lambda p: Path(p).name.replace(".dcm.avi", "")); stem2uid = dict(zip(stem, vids.StudyInstanceUID))
    toks = {}
    for d in tok_dirs:
        for f in glob.glob(f"{d}/tok/*.npz"):
            u = stem2uid.get(Path(f).stem)
            if u is not None: toks.setdefault(u, []).append(f)
    crops = pd.concat([fd.index(c, pd.read_parquet(v)) for c, v in zip(clip_dirs, video_files)]) if clip_dirs else pd.DataFrame(columns=["uid", "group", "file"])
    cmap = crops.groupby(["uid", "group"]).file.apply(list).to_dict()
    L = labels(list(toks))
    if split: L = L[L.Split.isin(split)]
    rows = [dict(uid=u, group=g, y=float(np.nan_to_num(L.at[u, f"{g}_stenosis"])), toks=toks[u], files=cmap.get((u, g), []))
            for u in L.index for g in fd.GROUPS]
    return pd.DataFrame(rows)


class Bags2(Dataset):
    def __init__(self, b, k, train): self.b, self.k, self.train = b.reset_index(drop=True), k, train
    def __len__(self): return len(self.b)
    def __getitem__(self, i):
        r = self.b.iloc[i]; cls = CLS[r.group]
        T = torch.zeros(KV, 2050); TM = torch.zeros(KV, dtype=torch.bool); toks = list(r.toks)
        if self.train: np.random.shuffle(toks)
        for j, f in enumerate(toks[:KV]):
            with np.load(f) as z: P, M, Gl = z["pooled"].astype(np.float32), z["mass"].astype(np.float32), z["glob"].astype(np.float32)
            m = M[cls]; p = (P[cls] * m[:, None]).sum(0) / max(m.sum(), 1e-6)
            T[j] = torch.from_numpy(np.concatenate([p, Gl, [np.log1p(m.sum()), 1.0]])); TM[j] = True
        files = list(r.files); R = CROP_RES; X = torch.zeros(self.k, 16, R, R); FR = torch.zeros(self.k, 8 * (R // 16) ** 2); CM = torch.zeros(self.k, dtype=torch.bool)
        if files:
            fr = []
            for f in files:
                with np.load(f) as z: fr.append(z[f"{r.group}_frac"].astype(np.float32))
            order = np.random.permutation(len(files)) if self.train else np.argsort([-x.sum() for x in fr])
            for j, o in enumerate(order[: self.k]):
                with np.load(files[o]) as z: x = torch.from_numpy(z[f"{r.group}_clip"]).float() / 255
                if self.train: x = (x * np.random.uniform(0.85, 1.15) + np.random.uniform(-0.05, 0.05)).clamp(0, 1)
                X[j], FR[j], CM[j] = x, torch.from_numpy(fr[o]), True
        return X, FR, CM, T, TM, fd.GROUPS.index(r.group), torch.tensor(r.y / 100, dtype=torch.float32)


class MIL2(MIL):
    def __init__(self, enc, train_blocks):
        super().__init__(enc, train_blocks); d = enc.embed_dim
        self.view_proj = nn.Sequential(nn.LayerNorm(2050), nn.Linear(2050, d), nn.GELU(), nn.Linear(d, d))
        self.type_emb = nn.Parameter(torch.zeros(2, d)); self.group_emb = nn.Parameter(torch.zeros(len(fd.GROUPS), d))

    def forward(self, X, FR, CM, T, TM, g):
        B, K = CM.shape; D = self.enc.embed_dim
        crop = X.new_zeros(B, K, D)
        if CM.any():
            gk = g[:, None].expand(B, K)[CM]
            x = (X[CM][:, None].repeat(1, 3, 1, 1, 1) - MEAN.to(X.device)) / STD.to(X.device)
            tok = self.enc(x); fr = FR[CM]
            logit = (tok * self.q[gk][:, None]).sum(-1) / tok.shape[-1] ** 0.5 + self.mask_w[gk][:, None] * torch.log(fr + 1e-3)
            crop[CM] = (logit.softmax(-1)[..., None] * tok).sum(1).to(crop.dtype)
        view = self.view_proj(T) + self.group_emb[g][:, None]
        inst = torch.cat([crop + self.type_emb[0], view.to(crop.dtype) + self.type_emb[1]], 1); M = torch.cat([CM, TM], 1)
        a = self.att_w(torch.tanh(self.att_v(inst)) * torch.sigmoid(self.att_u(inst)))[..., 0].float().masked_fill(~M, -1e4).softmax(-1)
        pooled = (a[..., None].to(inst.dtype) * inst).sum(1); self.last_pooled = pooled
        out = torch.stack([self.head[k](pooled[i]) for i, k in enumerate(g.tolist())])
        return out[:, 0], out[:, 1]


def run_batches(model, dl, dev):
    for X, FR, CM, T, TM, g, y in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yield model(X.to(dev, non_blocking=True), FR.to(dev), CM.to(dev), T.to(dev), TM.to(dev), g.to(dev)), y.to(dev)


@torch.inference_mode()
def predict(model, b, k, dev, bs):
    model.eval(); out = []
    for (s, l), _ in run_batches(model, DataLoader(Bags2(b, k, False), batch_size=bs, num_workers=8), dev):
        out.append(torch.stack([s.float(), l.float().sigmoid()], 1).cpu())
    p = torch.cat(out).numpy(); return b[["uid", "group"]].assign(pred_sev=p[:, 0] * 100, pred_bin=p[:, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--echojepa", default="../frozen/echojepa/ej_ft_ep15_encoder.pt"); ap.add_argument("--init", default="ft_v2_b6_s1/best.pt")
    ap.add_argument("--train-blocks", type=int, default=6); ap.add_argument("--k", type=int, default=4); ap.add_argument("--k-eval", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--bs", type=int, default=2); ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--steps-per-epoch", type=int, default=3000); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--out", default="ft_mil2")
    ap.add_argument("--groups", default="dist_lad,dist_lcx,pda,posterolateral"); ap.add_argument("--init-groups", default="dist_lad,dist_lcx,pda,posterolateral"); ap.add_argument("--group-weight", default="", help="sampling multipliers, e.g. dist_lcx:3,posterolateral:3"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--smoke", action="store_true"); ap.add_argument("--crop-res", type=int, default=224); ap.add_argument("--crops", default="v2", help="crop clip version: v2 (one box per clip) or v3 (tracked, crops.py --track)")
    a = ap.parse_args(); global CROP_RES; CROP_RES = a.crop_res; fd.GROUPS[:] = a.groups.split(","); out = Path(a.out); out.mkdir(exist_ok=True); dev = a.device; torch.manual_seed(a.seed); np.random.seed(a.seed)
    TV = ["train_extra_videos.parquet", "../step2/pilot_videos.parquet", "phys_trainval_videos.parquet", "train_y_videos.parquet"]
    tr = build(["tok_v1_trainx", "tok_v1_pilot", "tok_v1_phys", "tok_v1_trainy"], [f"clip_{a.crops}_{n}" for n in ("trainx", "pilot", "phys", "trainy")], TV, ["train"])
    va = build(["tok_v1_val"], [f"clip_{a.crops}_val"], ["val_videos.parquet"], ["val"]); te = build(["tok_v1_test"], [f"clip_{a.crops}_test"], ["test_videos.parquet"])
    if a.smoke: va, te = [d[d.uid.isin(d.uid.unique()[:100])] for d in (va, te)]
    Lva = labels(list(va.uid.unique())); Lte = labels(list(te.uid.unique()))
    print("bags train", len(tr), "with crops", int(tr.files.map(len).gt(0).sum()), "val", len(va), "test", len(te), flush=True)
    w = np.where(tr.y > 0, 0.4 / max((tr.y > 0).mean(), 1e-6), 0.6 / max((tr.y == 0).mean(), 1e-6))
    gw = {k: float(v) for k, v in (x.split(":") for x in a.group_weight.split(",") if x)}; w = w * tr.group.map(lambda g: gw.get(g, 1.0)).values
    dl = DataLoader(Bags2(tr, a.k, True), batch_size=a.bs, sampler=WeightedRandomSampler(w, a.steps_per_epoch * a.bs), num_workers=10, drop_last=True, persistent_workers=True)
    model = MIL2(load_echojepa(a.echojepa, dev), a.train_blocks).to(dev)
    if a.init:
        sd = torch.load(a.init, map_location=dev); old = a.init_groups.split(",")
        # Per-group parameters (query row, mask weight, MLP head) are copied by group name; groups absent from the
        # checkpoint keep their fresh initialisation.
        for gi, gname in enumerate(fd.GROUPS):
            if gname not in old: continue
            oi = old.index(gname)
            with torch.no_grad():
                model.q[gi].copy_(sd["q"][oi]); model.mask_w[gi].copy_(sd["mask_w"][oi])
                model.head[gi].load_state_dict({k.split(".", 2)[2]: v for k, v in sd.items() if k.startswith(f"head.{oi}.")})
                if "group_emb" in sd: model.group_emb[gi].copy_(sd["group_emb"][oi])
        sd = {k: v for k, v in sd.items() if not (k in ("q", "mask_w", "group_emb") or k.startswith("head."))}
        print("init", a.init, "groups from checkpoint", [g for g in fd.GROUPS if g in old], "new", [m for m in model.load_state_dict(sd, strict=False).missing_keys if not m.startswith("enc.")], flush=True)
    enc_p = [p for p in model.enc.parameters() if p.requires_grad]; head_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": a.lr}, {"params": head_p, "lr": a.lr * 20}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 20], total_steps=a.epochs * a.steps_per_epoch, pct_start=0.1)
    run = None
    if a.wandb:
        import wandb
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step3-seg-aware", name=f"ft-mil2-{a.out}", config=vars(a))
    best, t0 = -1, time.time()
    for ep in range(a.epochs):
        model.train(); tot = 0
        for i, ((s, l), y) in enumerate(run_batches(model, dl, dev)):
            loss = F.mse_loss(s.float(), y) + 0.3 * F.binary_cross_entropy_with_logits(l.float(), (y >= 0.7).float())
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item()
            if i % 200 == 0:
                print(f"ep {ep} step {i} loss {tot / (i + 1):.4f} {(time.time() - t0) / 60:.1f} min", flush=True)
                if run: run.log({"train/loss": tot / (i + 1)})
        pv = predict(model, va, a.k_eval, dev, 4); r = fd.study_r(pv, Lva)
        print(f"epoch {ep} val study r", {k: round(v, 3) for k, v in r.items()}, flush=True)
        if run: run.log({f"val/r_{k}": v for k, v in r.items()} | {"epoch": ep})
        score = float(np.nan_to_num(np.nanmean(list(r.values())), nan=0.0))
        if score > best:
            best = score; pv.to_parquet(out / "val_video_preds.parquet"); predict(model, te, a.k_eval, dev, 4).to_parquet(out / "test_video_preds.parquet")
            torch.save({k: v for k, v in model.state_dict().items() if not k.startswith("enc.") or any(k.startswith(f"enc.blocks.{j}.") for j in range(len(model.enc.blocks) - a.train_blocks, len(model.enc.blocks))) or k.startswith("enc.norm")}, out / "best.pt")
    pt = pd.read_parquet(out / "test_video_preds.parquet"); rt = fd.study_r(pt, Lte); auc = {}
    for g in fd.GROUPS:
        y = Lte[f"{g}_stenosis"].fillna(0).values >= thr(g); p = pt[pt.group == g].groupby("uid").pred_sev.mean().reindex(Lte.index).fillna(0).values
        auc[g] = roc_auc_score(y, p) if 0 < y.sum() < len(y) else float("nan")
    pd.DataFrame({"r": rt, "auroc": auc}).to_csv(out / "test_metrics.csv")
    print("best val", round(best, 3), "test study r", {k: round(v, 3) for k, v in rt.items()}, flush=True)
    print("test AUROC", {k: round(v, 3) for k, v in auc.items()}, "macro", round(float(np.nanmean(list(auc.values()))), 3), flush=True)
    if run: run.summary.update({f"test/r_{k}": v for k, v in rt.items()} | {f"test/auroc_{k}": v for k, v in auc.items()}); run.finish()


if __name__ == "__main__":
    main()
