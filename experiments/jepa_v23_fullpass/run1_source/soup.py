"""Weight soup of finetune_distal.py seeds: one model instead of an ensemble.

All seeds start from the same EJ-FT encoder and the same zero query / unit mask weight, so the trained encoder blocks,
final norm, query and mask weight are averaged (uniform soup). The MLP heads start from different random weights and
are not averaged: the first seed's heads are kept and retrained for --head-steps on the frozen averaged encoder.
Reports study-level val/test r for the soup before and after head retraining; saves predictions in the finetune_distal
format so ft_stack.py / benchmark scripts can read the directory."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
import finetune_distal as fd
from fit_heads import labels
from tokens import load_echojepa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", required=True); ap.add_argument("--out", default="ft_v2_soup"); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--groups", default="dist_lad,dist_lcx,pda,posterolateral"); ap.add_argument("--train-blocks", type=int, default=6)
    ap.add_argument("--head-steps", type=int, default=3000); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--train-clips", nargs="+", default=["clip_v2_trainx", "clip_v2_pilot", "clip_v2_phys", "clip_v2_trainy"])
    ap.add_argument("--train-videos", nargs="+", default=["train_extra_videos.parquet", "../step2/pilot_videos.parquet", "phys_trainval_videos.parquet", "train_y_videos.parquet"])
    ap.add_argument("--echojepa", default="../frozen/echojepa/ej_ft_ep15_encoder.pt"); ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args(); fd.GROUPS[:] = a.groups.split(","); out = Path(a.out); out.mkdir(exist_ok=True); dev = a.device; torch.manual_seed(0); np.random.seed(0)
    sds = [torch.load(f"{s}/best.pt", map_location="cpu") for s in a.seeds]
    soup = {k: (torch.stack([sd[k].float() for sd in sds]).mean(0).to(sds[0][k].dtype) if not k.startswith("head.") else sds[0][k]) for k in sds[0]}
    model = fd.Model(load_echojepa(a.echojepa, dev), a.train_blocks).to(dev); model.load_state_dict(soup, strict=False)
    va = fd.index("clip_v2_val", pd.read_parquet("val_videos.parquet")); te = fd.index("clip_v2_test", pd.read_parquet("test_videos.parquet"))
    Lva = labels(list(pd.read_parquet("val_videos.parquet").StudyInstanceUID.unique())); Lva = Lva[Lva.Split == "val"]
    Lte = labels(list(pd.read_parquet("test_videos.parquet").StudyInstanceUID.unique()))
    res = {}
    pv = fd.predict(model, va, dev, 16); res["soup_seed0_heads_val"] = fd.study_r(pv, Lva); print("soup, seed-0 heads, val", {k: round(v, 3) for k, v in res["soup_seed0_heads_val"].items()}, flush=True)
    # Retrain heads on the frozen averaged encoder.
    for p in model.parameters(): p.requires_grad = False
    hp = [p for n, p in model.named_parameters() if n.startswith("head.")]
    for p in hp: p.requires_grad = True
    tr = pd.concat([fd.index(c, pd.read_parquet(v)) for c, v in zip(a.train_clips, a.train_videos)]); tr = tr[tr.split == "train"]
    w = np.where(tr.y > 0, 0.4 / max((tr.y > 0).mean(), 1e-6), 0.6 / max((tr.y == 0).mean(), 1e-6))
    dl = DataLoader(fd.Clips(tr, True), batch_size=a.bs, sampler=WeightedRandomSampler(w, a.head_steps * a.bs), num_workers=8, drop_last=True)
    opt = torch.optim.AdamW(hp, lr=a.lr, weight_decay=0.05); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.head_steps, pct_start=0.1)
    model.train(); model.enc.eval(); tot = 0
    for i, (x, fr, g, y) in enumerate(dl):
        x, fr, g, y = x.to(dev, non_blocking=True), fr.to(dev), g.to(dev), y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, l = model(x, fr, g)
        loss = F.mse_loss(s.float(), y) + 0.3 * F.binary_cross_entropy_with_logits(l.float(), (y >= 0.7).float())
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        if i % 500 == 0: print(f"head step {i} loss {tot / (i + 1):.4f}", flush=True)
    pv = fd.predict(model, va, dev, 16); pt = fd.predict(model, te, dev, 16)
    res["soup_val"] = fd.study_r(pv, Lva); res["soup_test"] = fd.study_r(pt, Lte)
    print("soup, retrained heads, val", {k: round(v, 3) for k, v in res["soup_val"].items()}, flush=True)
    print("soup, retrained heads, test", {k: round(v, 3) for k, v in res["soup_test"].items()}, flush=True)
    pv.to_parquet(out / "val_video_preds.parquet"); pt.to_parquet(out / "test_video_preds.parquet")
    torch.save({k: v for k, v in model.state_dict().items() if k in soup}, out / "best.pt"); pd.DataFrame(res).T.to_csv(out / "metrics.csv")
    if a.wandb:
        import wandb
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step3-seg-aware", name=f"soup-{a.out}", config=vars(a))
        run.summary.update({f"{s}/r_{k}": v for s, d in res.items() for k, v in d.items()}); print(run.url); run.finish()


if __name__ == "__main__":
    main()
