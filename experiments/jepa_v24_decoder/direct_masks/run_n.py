"""Arm N of prereg_direct_masks.md: v19.2 with every mask taken from the segmentation network.  run_n.py DEVICE [N] [SHARD OF]"""
import ctypes, json, os, sys, time; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
from pathlib import Path
from types import SimpleNamespace
S3 = Path("/volume/DeepCoro/experiments/step3"); SRC = S3 / "v21_prep/src"; H = Path(__file__).parent; V5 = S3.parent / "nb3_arcade_pilot/seg_train/v5"
dev = sys.argv[1]; LIM = int(sys.argv[2]) if len(sys.argv) > 2 else 0; SH, OF = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
import importlib.util, numpy as np, pandas as pd, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
# segmentation network (class taken from the training script, not copied)
src = (V5 / "train_v5.py").read_text(); ns = {"__file__": str(V5 / "train_v5.py"), "__name__": "seg"}; argv = sys.argv; sys.argv = ["train_v5.py", "A1", "0", dev, "--smoke"]; exec(src[:src.index("AV = pd.read_csv")], ns); sys.argv = argv
net = ns["Cond"]("mit_b4", None).to(dev).eval(); net.load_state_dict(torch.load(V5 / "runs/names40_A3/best.pt", map_location="cpu", weights_only=False)); VIEWS = ns["VIEWS"]
sys.path[:0] = [str(SRC)]; sys.path.append("/volume/EchoJEPA")
from integrated_study import load_model, measured_forward
from integrated_data import StudyClips, one_study
import integrated_model as IM
spec = importlib.util.spec_from_file_location("bv4", S3 / "v4teacher_prep/scripts/build_v4_cache.py"); bv4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(bv4); assert bv4.VIEWS == VIEWS
torch.set_num_threads(4); torch.cuda.set_per_process_memory_fraction(24 / 48, dev)
V19 = S3 / "integrated_v19_occluded_v16e2_run1"; tr = json.loads((V19 / "run_config.json").read_text())["training"]
args = SimpleNamespace(**{**tr, "checkpoint": str(V19 / "epoch_02.pt"), "device": dev}); model, _, _ = load_model(args); model.eval(); model.soft_fallback_tau = .15
rows = pd.read_parquet("/volume/DeepCoro/experiments/cohorts/curated_v16/val_studies.parquet"); rows = rows[~rows.uid.astype(str).str.contains("::")].reset_index(drop=True)
stem = lambda f: Path(str(f)).name.replace(".dcm.avi", ""); CP = H / "conditions.pkl"
if not CP.exists():
    # left/right labels: the original source was deleted 2026-12-21; curated_v21 kept the same column for every validation video
    SL = S3.parent / "cohorts/curated_v21/side_lookup_v21.parquet"; allf = sorted({str(f) for fs in rows.files for f in fs}); lk = bv4.load_side_lookup(SL); assert all(lk.get(f, -1) in (0, 1) for f in allf)
    VF = H / "val_files.parquet"; pd.DataFrame({"FileName": allf}).to_parquet(VF); os.chmod(VF, 0o600); bv4.PILOT = VF; bv4.load_side_lookup = lambda: lk
    r = bv4.conditions(sorted({stem(f) for f in allf})); pd.to_pickle(r, CP); os.chmod(CP, 0o600)
cond = pd.read_pickle(CP); cond, flags = cond if isinstance(cond, tuple) else (cond, {}); print("conditions", len(cond), flags, flush=True)
if LIM: rows = rows.iloc[:LIM]
rows = rows.iloc[SH::OF].reset_index(drop=True)
OUT = H / f"n_val_{SH}of{OF}{'_smoke' if LIM else ''}.parquet"; state = {}; prev = pd.read_parquet(OUT).to_dict("records") if OUT.exists() and not LIM else []
rows = rows[~rows.uid.astype(str).isin({r["StudyInstanceUID"] for r in prev})].reset_index(drop=True); print("resuming after", len(prev), flush=True)
@torch.inference_mode()
def seg(clip, c):
    x = clip.to(dev).float(); x = x if x.shape[-2:] == (512, 512) else F.interpolate(x[:, None], (512, 512), mode="area")[:, 0]; best = None
    for sd in ([c[0]] if c[0] in (0, 1) else [0, 1]):
        with torch.autocast("cuda", dtype=torch.bfloat16): lo = net(x[:, None], torch.tensor([[float(sd), *map(float, c[1:4])]] * len(x), device=dev))
        p = lo.float().softmax(1)
        if best is None or p.max(1).values.mean() > best.max(1).values.mean(): best = p
    return F.interpolate(best, (224, 224), mode="area")
def decode(tokens, full):
    p = torch.stack([seg(c, k) for c, k in zip(state["clips"], state["cond"])]); assert p.shape[:2] == full.shape[:2] and p.shape[2] == IM.N_CLASSES, p.shape
    return p.clamp_min(1e-7).log()
model.decode = decode
dl = DataLoader(StudyClips(rows, model.groups, 12, sampling="peak_s2"), batch_size=1, collate_fn=one_study, num_workers=6); recs = list(prev); t0 = time.time(); files = [sorted(f)[:12] for f in rows.files]
with torch.inference_mode():
    for i, s in enumerate(dl):
        assert s["uid"] == rows.uid[i]; state.update(clips=s["clips"], cond=[cond[stem(f)] for f in files[i]]); assert len(state["clips"]) == len(state["cond"])
        r = measured_forward(model, s["clips"], args); rec = {"StudyInstanceUID": s["uid"]}
        for g, sv, p in zip(model.groups, r["severity"].float().cpu().tolist(), r["binary_probability"].float().cpu().tolist()): rec[f"{g}_sev"], rec[f"{g}_bin"] = float(sv), float(p)
        for n in ("calcif", "thrombus", "cto"): rec.update({f"{g}_lesion_{n}": float(x) for g, x in zip(model.groups, r[f"lesion_{n}_probability"].float().cpu().tolist())})
        rec.update({f"{g}_occluded": float(x) for g, x in zip(model.groups, r["occluded_probability"].float().cpu().tolist())}); rec.update({k: float(v.float().cpu().reshape(-1)[0]) for k, v in r["physiology"].items()})
        rec.update({f"{g}_ncrops": int(sum(c.group == gi for c in r["crop_specs"])) for gi, g in enumerate(model.groups)}); recs.append(rec)
        if i % 100 == 0: pd.DataFrame(recs).to_parquet(OUT); os.chmod(OUT, 0o600); print(f"{i}/{len(rows)} {time.time() - t0:.0f}s {torch.cuda.max_memory_allocated(dev) / 1e9:.1f}GB", flush=True)
pd.DataFrame(recs).to_parquet(OUT); os.chmod(OUT, 0o600); print("N_DONE", len(recs), f"{time.time() - t0:.0f}s")
