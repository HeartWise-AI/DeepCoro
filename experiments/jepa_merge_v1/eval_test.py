"""Predictions of one locked model on the fixed test cohort (or 20 validation studies as a check), v19.2's own frozen source. No labels are read.
Usage: eval_test.py {v19|A|N} {check20|test} cuda:N"""
import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import json, sys
from pathlib import Path
from types import SimpleNamespace
name, mode, dev = sys.argv[1:4]; ST = Path("/volume/DeepCoro/experiments/step3"); RUN = ST / "integrated_v19_occluded_v16e2_run1"; O = ST / "merge_v1/test_read"; sys.path[:0] = [str(RUN / "source")]
import numpy as np, pandas as pd, torch
import train_integrated_resumable as T
from experiment_protocol import file_sha256
CK = {"v19": (RUN / "epoch_02.pt", "c26894ec6eb7c7a8e3dec6b5264fbd6ae113205bc680ad3698ae9e467e057815"), "A": (ST / "merge_v1/merge_A.pt", "4dd48330cb6c2ddd986255ecfa5b60a2f749b72613e517c1e406e23de61eda42"),
      "N": (ST / "merge_v1/merge_A_newmasks.pt", "f168fd18fa214ba0dc361beb559601b454210f6a90e489427b34da23a55257aa")}  # merged A, new masks place the crops
SIDES = "/volume/DeepCoro/experiments/cohorts/curated_v21/side_lookup_v21.parquet"; BAGS_SHA = (O / "bags.sha256").read_text().split()[0]
SEGS = "prox_rca mid_rca dist_rca pda posterolateral left_main prox_lad mid_lad dist_lad D1 D2 prox_lcx mid_lcx dist_lcx om1 om2 bx lvp".split()
def main():
    ck, sha = CK[name]; assert file_sha256(str(ck)) == sha, "checkpoint is not the locked one"
    a = SimpleNamespace(**json.loads((RUN / "run_config.json").read_text())["training"]); a.device, a.checkpoint, a.side_source, a.wandb, a.memory_gb = dev, str(ck), SIDES, False, 18
    if mode == "test": assert file_sha256(str(O / "bags.json")) == BAGS_SHA, "cohort file changed"; rows = [(str(r["StudyInstanceUID"]), list(r["FileNames"])) for r in json.loads((O / "bags.json").read_text())["studies"]]; assert len(rows) == 2148
    else: rows = [(str(r["StudyInstanceUID"]), list(r["FileNames"])) for r in json.loads((ST / "merge_v1/bags_early.json").read_text())["studies"][:20]]
    rows = pd.DataFrame(rows, columns=["uid", "files"]).assign(patient_id_anon="blank", **{f"{g}_stenosis": np.nan for g in SEGS}); out = O / f"{name}_{mode}"  # labels stay blank
    torch.set_num_threads(a.threads); T.memory_limit(dev, 18); model, *_ = T.load_model(a); model.patched_filter = bool(getattr(a, "patched_filter", True)); model.soft_fallback_tau = getattr(a, "soft_fallback_tau", None); model.eval(); model.decoder_checkpointing = False
    pred, _ = T.resumable_validation(model, rows, a, str(out), sha, T.json_fingerprint({"set": mode, "uids": rows.uid.tolist()})); pred.to_parquet(out / "predictions.parquet")
    if mode == "check20":
        q = pd.read_parquet(ST / "merge_v1/A_early_predictions.parquet") if name == "A" else pd.read_parquet(ST / "merge_v1/N_early/val_predictions.parquet") if name == "N" else pd.read_parquet(RUN / "epoch_02_val/val_predictions.parquet"); q = q.set_index("StudyInstanceUID") if "StudyInstanceUID" in q else q; q.index = q.index.astype(str)
        c = [x for x in pred if x in q and x.endswith("_sev")]; d = np.abs(pred[c].to_numpy(float) - q.reindex(pred.index.astype(str))[c].to_numpy(float)); print("CHECK stenosis points: mean", d.mean(), "max", d.max()); assert d.mean() < .1
    print("EVAL_TEST_DONE", name, mode, len(pred))
if __name__ == "__main__": main()
