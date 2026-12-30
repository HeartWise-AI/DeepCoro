"""Per-(study, segment) pooled bag vectors and predictions from a trained finetune_mil2.py model (frozen), for heads
trained on top of the same network (e.g. LAD FFR/iFR). Saves <out>/<split>.npz with uid, group, feat (N, D), sev, bin."""
import argparse
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
import finetune_distal as fd
from finetune_mil2 import MIL2, Bags2, build
from tokens import load_echojepa

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="ft_all18w_c/best.pt"); ap.add_argument("--out", default="bagfeat_all18w_c")
ap.add_argument("--groups", default="left_main,prox_lad,mid_lad,dist_lad,D1,D2")
ap.add_argument("--all-groups", default="prox_rca,mid_rca,dist_rca,pda,posterolateral,left_main,prox_lad,mid_lad,dist_lad,D1,D2,prox_lcx,mid_lcx,dist_lcx,om1,om2,bx,lvp")
ap.add_argument("--uids", default="../step1/lad_physiology_labels.parquet"); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--crops", default="v4")
a = ap.parse_args(); fd.GROUPS[:] = a.all_groups.split(","); dev = a.device; out = Path(a.out); out.mkdir(exist_ok=True)
model = MIL2(load_echojepa("../frozen/echojepa/ej_ft_ep15_encoder.pt", dev), 6).to(dev)
print(model.load_state_dict(torch.load(a.ckpt, map_location=dev), strict=False).unexpected_keys, flush=True); model.eval()
keep = set(pd.read_parquet(a.uids).StudyInstanceUID); want = a.groups.split(",")
SETS = {"trainval": (["tok_v1_pilot", "tok_v1_phys", "tok_v1_val", "tok_v1_trainx", "tok_v1_trainy"], ["pilot", "phys", "val", "trainx", "trainy"],
                     ["../step2/pilot_videos.parquet", "phys_trainval_videos.parquet", "val_videos.parquet", "train_extra_videos.parquet", "train_y_videos.parquet"]),
        "test": (["tok_v1_test"], ["test"], ["test_videos.parquet"])}
for name, (toks, sets, vids) in SETS.items():
    b = build(toks, [f"clip_{a.crops}_{s}" for s in sets], vids); b = b[b.uid.isin(keep) & b.group.isin(want)].reset_index(drop=True)
    print(name, "bags", len(b), "studies", b.uid.nunique(), flush=True)
    F, S, Bn = [], [], []
    with torch.inference_mode():
        for X, FR, CM, T, TM, g, _ in DataLoader(Bags2(b, 8, False), batch_size=4, num_workers=8):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s, l = model(X.to(dev), FR.to(dev), CM.to(dev), T.to(dev), TM.to(dev), g.to(dev))
            F.append(model.last_pooled.float().cpu()); S.append(s.float().cpu() * 100); Bn.append(l.float().sigmoid().cpu())
    np.savez(out / f"{name}.npz", uid=b.uid.values, group=b.group.values, feat=torch.cat(F).numpy(), sev=torch.cat(S).numpy(), bin=torch.cat(Bn).numpy())
    print("saved", name, flush=True)
