"""Label-free predictions on the reader-study studies already read (protocol amendment 2026-12-28), or 20 validation studies as a check.
eval_readers.py {A|N|v24} {check20|readers} cuda:N   Only % stenosis is compared later, with the readers, never with the cath report."""
import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import json, os, sys
from pathlib import Path
from types import SimpleNamespace
os.umask(0o077); name, mode, dev = sys.argv[1:4]; assert dev != "cuda:0"; ST = Path("/volume/DeepCoro/experiments/step3"); V19 = ST / "integrated_v19_occluded_v16e2_run1"; V24 = ST / "integrated_v24_run1"; O = ST / "reader_study_v1/daily/ondemand/models_20261228"
RUN, CK, SHA, REF = {"A": (V19, ST / "merge_v1/merge_A.pt", "4dd48330", ST / "merge_v1/A_early_predictions.parquet"), "N": (V19, ST / "merge_v1/merge_A_newmasks.pt", "f168fd18", ST / "merge_v1/N_early/val_predictions.parquet"), "v24": (V24, V24 / "epoch_03.pt", "", V24 / "epoch_03_val/val_predictions.parquet")}[name]; sys.path[:0] = [str(RUN / "source")]
import numpy as np, pandas as pd, torch
import train_integrated_resumable as T
from experiment_protocol import file_sha256
SEGS = "prox_rca mid_rca dist_rca pda posterolateral left_main prox_lad mid_lad dist_lad D1 D2 prox_lcx mid_lcx dist_lcx om1 om2 bx lvp".split()
def main():
    sha = file_sha256(str(CK)); assert sha.startswith(SHA); a = SimpleNamespace(**json.loads((RUN / "run_config.json").read_text())["training"]); a.device, a.checkpoint, a.side_source, a.wandb, a.memory_gb = dev, str(CK), "/volume/DeepCoro/experiments/cohorts/curated_v21/side_lookup_v21.parquet", False, 18
    if mode == "readers":
        D = Path("/media/data1/datasets/DeepCoro/labelbox_reader_study_v1"); seg = [p for p in D.rglob("export_20261228_1609ET_segments.csv")][0]; k = pd.read_csv(seg).dropna(subset=["pct"]).global_key.unique(); m = pd.read_csv(D / "manifest_private.csv"); u = sorted(m[m.global_key.isin(k)].StudyInstanceUID.astype(str))
        b = {str(r["StudyInstanceUID"]): list(r["FileNames"]) for r in json.loads((ST / "curated_test_bags_v1/bags.json").read_text())["studies"]}; rows = [(x, b[x]) for x in u]; assert len(rows) == 81
    else: rows = [(str(r["StudyInstanceUID"]), list(r["FileNames"])) for r in json.loads((ST / "merge_v1/bags_early.json").read_text())["studies"][:20]]
    rows = pd.DataFrame(rows, columns=["uid", "files"]).assign(patient_id_anon="blank", **{f"{g}_stenosis": np.nan for g in SEGS}); out = O / f"{name}_{mode}"; out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.threads); T.memory_limit(dev, 18); model, *_ = T.load_model(a); model.patched_filter = bool(getattr(a, "patched_filter", True)); model.soft_fallback_tau = getattr(a, "soft_fallback_tau", None); model.eval()
    if hasattr(model, "decoder_checkpointing"): model.decoder_checkpointing = False
    pred, _ = T.resumable_validation(model, rows, a, str(out), sha, T.json_fingerprint({"set": mode, "uids": rows.uid.tolist()})); pred.to_parquet(out / "predictions.parquet")
    if mode == "check20":
        q = pd.read_parquet(REF); q = q.set_index("StudyInstanceUID") if "StudyInstanceUID" in q else q; q.index = q.index.astype(str); c = [f"{g}_sev" for g in SEGS]; q = q.reindex(pred.index.astype(str))[c]; d = np.abs(pred[c].to_numpy(float) - q.to_numpy(float)); print("CHECK studies matched", int(q.notna().all(axis=1).sum()), "stenosis points: mean", np.nanmean(d), "max", np.nanmax(d)); assert np.nanmean(d) < .1
    print("EVAL_READERS_DONE", name, mode, len(pred))
if __name__ == "__main__": main()
