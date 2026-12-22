"""Validation-only inference of one DeepCORO-JEPA checkpoint on a chosen bag file (prereg_v25 sections 3-4). Uses the producer run's own frozen source.
Refuses any study that is not in the curated_v21 validation set, so the test set cannot be read here.
Usage: python eval_bags.py RUN_DIR EPOCH_PT BAGS.json SIDE_LOOKUP.parquet OUT_DIR cuda:N [--limit N] [--check VAL_PREDICTIONS.parquet]"""
import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import argparse, json, sys
from pathlib import Path
from types import SimpleNamespace
p = argparse.ArgumentParser(); [p.add_argument(x) for x in ("run", "ckpt", "bags", "sides", "out", "dev")]; p.add_argument("--limit", type=int); p.add_argument("--check"); p.add_argument("--memory-gb", type=float, default=18); a = p.parse_args()
SRC = Path(a.run) / "source"; sys.path[:0] = [str(SRC)]
import numpy as np, pandas as pd, torch
import train_integrated_resumable as T
from experiment_protocol import file_sha256
def main():
    cfg = json.loads((Path(a.run) / "run_config.json").read_text()); args = SimpleNamespace(**cfg["training"])
    args.device, args.checkpoint, args.side_source, args.wandb, args.memory_gb = a.dev, a.ckpt, a.sides, False, a.memory_gb
    val = pd.read_parquet("/volume/DeepCoro/experiments/cohorts/curated_v21/val_studies.parquet"); bags = {str(r["StudyInstanceUID"]): r["FileNames"] for r in json.loads(Path(a.bags).read_text())["studies"]}
    extra = set(bags) - set(val.uid.astype(str)); assert not extra, f"{len(extra)} studies outside validation: refused"
    rows = val[val.uid.astype(str).isin(bags)].copy(); rows["files"] = rows.uid.astype(str).map(bags); rows = rows.reset_index(drop=True)
    if a.limit: rows = rows.iloc[:a.limit]
    torch.set_num_threads(args.threads); T.memory_limit(a.dev, args.memory_gb); model, *_ = T.load_model(args); model.patched_filter = bool(getattr(args, "patched_filter", True)); model.soft_fallback_tau = getattr(args, "soft_fallback_tau", None); model.eval()
    if getattr(args, "decoder_checkpointing", False): model.decoder_checkpointing = False
    pred, audit = T.resumable_validation(model, rows, args, a.out, file_sha256(a.ckpt), T.json_fingerprint({"bags": file_sha256(a.bags), "sides": file_sha256(a.sides), "limit": a.limit}))
    pred.to_parquet(Path(a.out) / "val_predictions.parquet"); print("studies", len(pred), "views/study", round(audit.full_views.mean(), 2), "sec/study", round(audit.seconds.mean(), 2))
    if a.check:
        q = pd.read_parquet(a.check); q = q.set_index("StudyInstanceUID") if "StudyInstanceUID" in q else q; c = [x for x in pred.columns if x in q]; d = (pred[c].astype(float) - q.reindex(pred.index)[c].astype(float)).abs()
        print("check vs saved predictions: columns", len(c), "max abs diff", float(np.nanmax(d.to_numpy())), "mean", float(np.nanmean(d.to_numpy())))
    print("EVAL_BAGS_DONE")
if __name__ == "__main__": main()
