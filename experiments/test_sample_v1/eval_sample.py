"""Run one checkpoint with its run's own frozen source on the fixed test sample (or, for the check, on validation studies).
Usage: eval_sample.py RUN_DIR EPOCH_PT {sample|check20} OUT_DIR cuda:N"""
import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import json, sys
from pathlib import Path
from types import SimpleNamespace
run, ck, mode, out, dev = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5]; sys.path[:0] = [str(run / "source")]
import numpy as np, pandas as pd, torch
import train_integrated_resumable as T
from experiment_protocol import file_sha256
SEGS = "prox_rca mid_rca dist_rca pda posterolateral left_main prox_lad mid_lad dist_lad D1 D2 prox_lcx mid_lcx dist_lcx om1 om2 bx lvp".split(); O = Path("/volume/DeepCoro/experiments/step3/test_sample_20261225")
def main():
    a = SimpleNamespace(**json.loads((run / "run_config.json").read_text())["training"]); a.device, a.checkpoint, a.wandb, a.memory_gb = dev, ck, False, 18
    if mode == "check20": v = pd.read_parquet("/volume/DeepCoro/experiments/cohorts/curated_v21/val_studies.parquet"); rows = v[v.files.map(len) > 0].iloc[:20][["uid", "files"]].reset_index(drop=True)
    else: rows = pd.DataFrame([(str(r["StudyInstanceUID"]), list(r["FileNames"])) for k in ("test", "y2025") for r in json.loads((O / f"bags_{k}.json").read_text())["studies"]], columns=["uid", "files"]); assert len(rows) == 1000
    rows = rows.assign(patient_id_anon="blank", **{f"{g}_stenosis": np.nan for g in SEGS})  # the loader needs these columns; labels stay blank
    import os; rows = rows.iloc[:int(os.environ.get("SMOKE", len(rows)))]
    torch.set_num_threads(a.threads); T.memory_limit(dev, 18); model, *_ = T.load_model(a); model.patched_filter = bool(a.patched_filter); model.soft_fallback_tau = a.soft_fallback_tau; model.decoder_checkpointing = False
    pred, _ = T.resumable_validation(model, rows, a, out, file_sha256(ck), T.json_fingerprint({"set": mode, "uids": rows.uid.astype(str).tolist()})); pred.to_parquet(out / "predictions.parquet")
    if mode == "check20":
        q = pd.read_parquet(run / f"epoch_{Path(ck).stem[-2:]}_val/val_predictions.parquet"); q = q.set_index("StudyInstanceUID") if "StudyInstanceUID" in q else q; q.index = q.index.astype(str); c = [x for x in pred if x in q and not x.endswith("_logit")]
        d = float(np.nanmax((pred[c].astype(float) - q.reindex(pred.index.astype(str))[c].astype(float).to_numpy()).abs().to_numpy())); print("CHECK max difference", d, "columns", len(c)); assert d < .01, "tool does not reproduce the saved validation predictions"
    print("EVAL_SAMPLE_DONE", len(pred))
if __name__ == "__main__": main()
