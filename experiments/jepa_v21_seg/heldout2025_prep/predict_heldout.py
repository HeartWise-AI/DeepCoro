"""Descriptive 2025 held-out row (prereg_v21.md deviation of 2026-12-15 00:23 ET): run a locked checkpoint through its producer
run's OWN validation function (train_integrated_resumable.resumable_validation, source snapshot unchanged) on a given frozen bag
set, with the run's training args, the locked checkpoint, and the run's crop planning (patched_filter / soft_fallback_tau).
Writes <out>/predictions.parquet (same columns as epoch_0N_val/val_predictions.parquet) and <out>/pass_audit.csv.
Check mode (BAGS=val, N>0): first N regular validation studies; must equal the run's own val_predictions exactly.
Usage: predict_heldout.py RUN CHECKPOINT EPOCH {heldout2025|val} OUT DEVICE [N]"""
import hashlib, json, sys
from pathlib import Path
from types import SimpleNamespace
import pandas as pd, torch
if len(sys.argv) > 1:  # spawned DataLoader workers re-import this module: they need the producer source on the path too
    sys.path[:0] = [str(Path(sys.argv[1]) / "source"), str(Path(sys.argv[1]) / "source" / "echojepa")]



def main():
    run, ckpt, epoch, which, out, device = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4], Path(sys.argv[5]), sys.argv[6]
    n = int(sys.argv[7]) if len(sys.argv) > 7 else 0
    cfg = json.loads((run / "run_config.json").read_text()); src = run / "source"
    for rel, h in json.load(open(src / "snapshot_manifest.json"))["files"].items():
        assert hashlib.sha256(open(src / rel, "rb").read()).hexdigest() == h, f"producer source {rel} changed"
    import train_integrated_resumable as T  # producer snapshot
    from integrated_study import load_model  # noqa: E402
    from integrated_inputs import with_frozen_input_bags  # noqa: E402

    root = Path(cfg["readability_root"])
    H = Path("/volume/DeepCoro/experiments/cohorts/curated_v21")
    table_path, bags_path = ((H / "val_2025_heldout_studies.parquet", H / "val_2025_heldout_bags.json") if which == "heldout2025"
                             else (root / "val_studies.parquet", root / "val_bags.json"))
    table = pd.read_parquet(table_path)
    table = table.loc[table.files.map(len) > 0].copy()
    bags_sha = json.load(open(bags_path)).get("canonical_cohort_sha256")
    table, _ = with_frozen_input_bags(table, bags_path, cfg["training"]["max_views"], bags_sha)
    rows = table.reset_index(drop=True)
    if n: rows = rows.iloc[:n].reset_index(drop=True)
    args = SimpleNamespace(**{**cfg["training"], "checkpoint": ckpt, "device": device, "train_blocks": 0})
    torch.manual_seed(args.seed)
    model, _, _ = load_model(args); model.eval()
    model.patched_filter = bool(getattr(args, "patched_filter", True))  # exactly as train_integrated_resumable.py lines 318-319
    model.soft_fallback_tau = getattr(args, "soft_fallback_tau", None)
    csha = hashlib.sha256(open(ckpt, "rb").read()).hexdigest()
    print(json.dumps({"run": run.name, "epoch": epoch, "checkpoint_sha256": csha[:12], "set": which, "studies": len(rows),
                      "patched_filter": getattr(model, "patched_filter", "n/a"), "soft_fallback_tau": getattr(model, "soft_fallback_tau", "n/a")}), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    pred, audit = T.resumable_validation(model, rows, args, out, csha, "heldout2025_descriptive", run=None, epoch=epoch)
    pred.to_parquet(out / "predictions.parquet"); audit.to_csv(out / "pass_audit.csv", index=False)
    if which == "val" and n:
        ref = pd.read_parquet(run / f"epoch_0{epoch}_val/val_predictions.parquet").reindex(pred.index)[pred.columns]
        d = (pred - ref).abs(); print(json.dumps({"check": "val_equivalence", "studies": n, "max_abs_diff_all_columns": float(d.max().max())}), flush=True)
    print("HELDOUT_DONE", flush=True)


if __name__ == "__main__":
    main()
