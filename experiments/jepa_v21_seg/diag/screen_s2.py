"""Step 7 screen S2 (validation only): deployed v19.2 (v19 e2) with the mask decoder body swapped to mixed_v2 (v4 teacher) and
step-6 F1 soft-fallback crops (tau .15), patched catheter filter; NO training. Code = step3/v21_prep/src (v4teacher_prep src +
F1). Rows = cohorts/curated_v16 val_studies (the v19 validation cohort), files sorted, max 12 views, peak_s2.
  screen_s2.py ARM DEVICE [N]   ARM = new (mixed_v2 + F1) | ctl (v19 e2 as is, in v21 src: patched filter only; parity check)
Output: diag/s2_<arm>_val_predictions.parquet (same columns as epoch_02_val/val_predictions.parquet)."""
import ctypes, json, sys, time
ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
from pathlib import Path
from types import SimpleNamespace
SRC = Path("/volume/DeepCoro/experiments/step3/v21_prep/src"); STEP3 = SRC.parents[1]
sys.path[:0] = [str(SRC)]; sys.path.append("/volume/EchoJEPA")
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from integrated_study import load_model, measured_forward
from integrated_data import StudyClips, one_study
arm, dev = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else None
OUT = Path(__file__).parent / f"s2_{arm}_val_predictions.parquet"
V19 = STEP3 / "integrated_v19_occluded_v16e2_run1"
tr = json.loads((V19 / "run_config.json").read_text())["training"]
args = SimpleNamespace(**{**tr, "checkpoint": str(V19 / "epoch_02.pt"), "device": dev})
model, _, _ = load_model(args); model.eval()
if arm == "new":
    v2 = torch.load(STEP3 / "v4teacher_prep/integrated_decoder_mixed_v2/best.pt", map_location="cpu", weights_only=False)["decoder"]
    sd = model.mask_decoder.state_dict(); model.mask_decoder.load_state_dict({**sd, **{k: v.to(sd[k].device) for k, v in v2.items()}}, strict=True)
    model.soft_fallback_tau = 0.15
rows = pd.read_parquet(Path("/volume/DeepCoro/experiments/cohorts/curated_v16/val_studies.parquet"))
rows = rows[~rows.uid.astype(str).str.contains("::")].reset_index(drop=True)
done = pd.read_parquet(OUT) if OUT.exists() else None
if done is not None: rows = rows[~rows.uid.astype(str).isin(done.StudyInstanceUID)].reset_index(drop=True)
if N: rows = rows.iloc[:N]
dl = DataLoader(StudyClips(rows, model.groups, 12, sampling="peak_s2"), batch_size=1, collate_fn=one_study, num_workers=4)
recs = [] if done is None else done.to_dict("records"); t0 = time.time()
with torch.inference_mode():
    for i, s in enumerate(dl):
        r = measured_forward(model, s["clips"], args); rec = {"StudyInstanceUID": s["uid"]}
        for g, sv, p in zip(model.groups, r["severity"].float().cpu().tolist(), r["binary_probability"].float().cpu().tolist()):
            rec[f"{g}_sev"], rec[f"{g}_bin"] = float(sv), float(p)
        for n in ("calcif", "thrombus", "cto"):
            rec.update({f"{g}_lesion_{n}": float(x) for g, x in zip(model.groups, r[f"lesion_{n}_probability"].float().cpu().tolist())})
        rec.update({f"{g}_occluded": float(x) for g, x in zip(model.groups, r["occluded_probability"].float().cpu().tolist())})
        rec.update({k: float(v.float().cpu().reshape(-1)[0]) for k, v in r["physiology"].items()})
        rec.update({f"{g}_ncrops": int(sum(c.group == gi for c in r["crop_specs"])) for gi, g in enumerate(model.groups)})
        recs.append(rec)
        if i % 200 == 0:
            pd.DataFrame(recs).to_parquet(OUT); print(f"{i}/{len(rows)} {time.time()-t0:.0f}s", flush=True)
pd.DataFrame(recs).to_parquet(OUT); print(f"S2_DONE {arm} {len(recs)} {time.time()-t0:.0f}s")
