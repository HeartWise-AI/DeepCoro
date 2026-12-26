"""Veto step of prereg_merge.md: v21_heldout2025/predict_heldout.py unchanged, except that the run-side lookup (table deleted 2026-12-21) comes from side_lookup_v21.parquet.
Usage: heldout2025.py RUN CHECKPOINT EPOCH {heldout2025|val} OUT DEVICE [N]"""
import importlib.util, sys; from pathlib import Path
P = "/volume/DeepCoro/experiments/step3/v21_heldout2025/predict_heldout.py"; spec = importlib.util.spec_from_file_location("predict_heldout", P); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
if __name__ == "__main__":
    import json, pandas as pd, train_integrated_resumable as T
    old = json.loads((Path(sys.argv[1]) / "run_config.json").read_text())["training"]["side_source"]; assert not Path(old).exists()
    T._SIDE_LOOKUPS[old] = T.load_side_lookup("/volume/DeepCoro/experiments/cohorts/curated_v21/side_lookup_v21.parquet")
    n = int(sys.argv[7]) if len(sys.argv) > 7 else 0
    if n and sys.argv[4] == "heldout2025":  # first N held-out studies
        orig = T.resumable_validation; T.resumable_validation = lambda model, rows, *a, **k: orig(model, rows.iloc[:n].reset_index(drop=True), *a, **k)
    M.main()
