"""All outputs of model v26 (merged A crops-only) on validation, with the PACS-AI container code and the released model.safetensors. No test data.
diag = 4,647 diagnostic validation studies, post = 1,519 post-PCI validation rows (stent annotation threshold). Workers share parts of 100 through lock files.
Usage: run_val.py {check|diag|post} cuda:N"""
import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import json, os, sys, time
from pathlib import Path
from types import SimpleNamespace
C = Path("/volume/wt/pab-jepa-fixture/inference-models/DeepCORO-JEPA/models/deepcoro_model"); sys.path[:0] = [str(C), str(C / "echojepa_src")]; os.umask(0o077)
import numpy as np, pandas as pd, torch
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from integrated_multilayer import multilayer_model_from_payload, reduce_inference_memory
from integrated_study import StudyClips, measured_forward, one_study
M = Path("/media/data1/models/DeepCoro_Integrated/v26"); O = Path("/volume/DeepCoro/experiments/step3/release_v26/mem231"); O.mkdir(exist_ok=True)
SRC = {"diag": "/volume/DeepCoro/experiments/cohorts/curated_v21/val_studies.parquet", "post": "/volume/DeepCoro/experiments/cohorts/curated_v15/val_post_rows.parquet"}
def load(dev):
    s = json.loads((M / "model_config.json").read_text()); m = multilayer_model_from_payload({"bundle_schema": s["bundle_schema"], "groups": tuple(s["groups"]), "decoder_width": s["decoder_width"], "block_indices_zero_based": s["block_indices_zero_based"], "physiology": s["physiology"], "state_dict": load_file(str(M / "model.safetensors"))}, device=dev)
    assert m.mask_decoder_views is not None; return reduce_inference_memory(m.eval())
def rows(kind):
    v = pd.read_parquet(SRC[kind]); f = [list(x) if kind == "diag" else sorted(list(x))[:12] for x in v.files]; d = pd.DataFrame({"uid": v.uid.astype(str), "files": f, "patient_id_anon": "blank"}); g = json.loads((M / "model_config.json").read_text())["groups"]; return d.assign(**{f"{x}_stenosis": np.nan for x in g})
def predict(model, d, dev):
    a = SimpleNamespace(device=dev, full_res=224, crop_res=320, max_views=12, crops_per_group=4); out = []; f = lambda x: x.detach().float().cpu().reshape(-1).tolist()
    for s in DataLoader(StudyClips(d, model.groups, max_views=12, sampling="peak_s2"), batch_size=1, collate_fn=one_study, num_workers=6):
        with torch.inference_mode(): r = measured_forward(model, s["clips"], a)
        o = {"StudyInstanceUID": str(s["uid"])}
        for n, k in (("sev", "severity"), ("bin", "binary_probability"), ("occluded", "occluded_probability"), *((x, f"{x}_probability") for x in ("stent", "timi", "failed", "lesion_calcif", "lesion_thrombus", "lesion_cto"))): o.update({f"{g}_{n}": v for g, v in zip(model.groups, f(r[k]))})
        o.update({k: f(v)[0] for k, v in r["physiology"].items()}); o.update({f"study_lesion_{n}": f(r[f"lesion_{n}_study_logit"])[0] for n in ("calcif", "thrombus", "cto")}); o["dominance_logit"] = f(r["dominance_logit"])[0]; out.append(o)
    return pd.DataFrame(out).set_index("StudyInstanceUID")
def main():
    mode, dev = sys.argv[1:3]; assert dev in ("cuda:2", "cuda:3"); model = load(dev)
    if mode == "check":
        t = time.time(); p = predict(model, rows("diag").iloc[:20], dev); q = pd.read_parquet("/volume/DeepCoro/experiments/step3/merge_v1/why_masks/mixed_full_predictions.parquet"); q.index = q.index.astype(str); c = [x for x in p if x in q]; D = np.nanmax(np.abs(p[c].to_numpy(float) - q.loc[p.index, c].to_numpy(float))); print("columns compared", len(c), "of", q.shape[1], "largest difference", D, "seconds per study", round((time.time() - t) / 20, 1)); assert D < 1e-3; print("RELEASE_CHECK_OK"); return
    d = rows(mode); P = O / f"{mode}_parts"; P.mkdir(exist_ok=True)
    for i in range(0, len(d), 100):
        f, l = P / f"{i:06d}.parquet", P / f"{i:06d}.lock"
        if f.exists(): continue
        try: fd = os.open(l, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
        except FileExistsError:
            try: os.kill(int(l.read_text()), 0); continue
            except (ProcessLookupError, ValueError): l.write_text(str(os.getpid()))
        t = time.time(); x = d.iloc[i:i + 100].reset_index(drop=True); q = predict(model, x, dev); assert list(q.index) == x.uid.tolist(); q.to_parquet(f"{f}.tmp"); os.replace(f"{f}.tmp", f); l.unlink(); print(mode, i, len(q), round(time.time() - t), "s", dev, flush=True)
    print("RUN_VAL_DONE", mode, dev, flush=True)
if __name__ == "__main__": main()
