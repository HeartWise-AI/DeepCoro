"""Before any v21 test read: the v21 entrypoint's forward (study_forward + crop settings from run_config) must reproduce the
run's own validation predictions on the first N validation studies. Validation only; no test file is opened.
Usage: python val_equivalence_check.py RUN EPOCH N DEVICE"""
import importlib.util, json, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd, torch
run, ep, n, dev = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
spec = importlib.util.spec_from_file_location("ent", Path(__file__).parent / "source/infer_integrated_frozen_bags.py")
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
cfg = json.loads((run / "run_config.json").read_text()); t = cfg["training"]
proto = {"producer_run": str(run), "producer_source": str(run / "source"), "producer_source_sha256": cfg["source_snapshot_sha256"],
         "forward": {"frame_sampling": t.get("frame_sampling", "uniform16")}}
rt = E.activate_runtime(proto)
margs = SimpleNamespace(**{**t, "checkpoint": str(run / f"epoch_0{ep}.pt"), "device": dev, "train_blocks": 0})
model, _, _ = rt.load_model(margs); model.eval()
model.patched_filter = bool(t.get("patched_filter", True)); model.soft_fallback_tau = t.get("soft_fallback_tau", None)
_, cases = E.read_bags(Path(cfg["readability_root"]) / "val_bags.json", expected_studies=4647)
ref = pd.read_parquet(run / f"epoch_0{ep}_val/val_predictions.parquet")
ds = E.RawBags(cases[:n], proto); rows = {}
with torch.inference_mode():
    for i in range(n):
        smp = ds[i]; res, _ = E.study_forward(rt, model, smp["clips"], margs, cases[i]["FileNames"], None)
        r = {}
        for g, s_, b in zip(model.groups, res["severity"].float().cpu().tolist(), res["binary_probability"].float().cpu().tolist()):
            r[f"{g}_sev"], r[f"{g}_bin"] = s_, b
        rows[smp["uid"]] = r
got = pd.DataFrame.from_dict(rows, orient="index"); exp = ref.reindex(got.index)[got.columns]
d = (got - exp).abs()
print(json.dumps({"run": run.name, "epoch": ep, "studies": n, "patched_filter": model.patched_filter, "soft_fallback_tau": model.soft_fallback_tau,
                  "max_abs_diff_sev": float(d.filter(like="_sev").max().max()), "max_abs_diff_bin": float(d.filter(like="_bin").max().max()),
                  "median_abs_diff_sev": float(np.nanmedian(d.filter(like="_sev").to_numpy()))}, indent=1))
