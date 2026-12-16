"""v21 locked-model lesion extraction (adapted from v19_lesion_eval_v1/extract.py, 2026-12-16 ET).
Differences from v19: the model code is the producer run's own source snapshot (not the live step3 tree); the checkpoint comes
from the run's test validation_selection.json lock (sha re-checked); crop planning (patched_filter, soft_fallback_tau) and all
model args come from the producer run_config, exactly as train_integrated_resumable.py set them for validation.
Writes CTO / thrombus / calcification probabilities per segment, study lesion logits, P(occluded) and severity, in resumable
200-study parts, then (on completion) {split}_lesions.parquet with score_v21.py's separate-table columns.
Usage: extract_v21.py ARM BAGS.json OUT_DIR DEVICE [N_FIRST]   (N_FIRST: equivalence check on the first N studies)"""
import sys, json, hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd, torch

ST = Path("/volume/DeepCoro/experiments/step3")
arm, bags, out, device = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4]
nfirst = int(sys.argv[5]) if len(sys.argv) > 5 else None
run = ST / f"integrated_v21_{arm}_run1"
lock = json.load(open(ST / f"integrated_v21_{arm}_curated_test_eval_v1/validation_selection.json"))
CKPT = lock["selected"]["checkpoint"]
assert hashlib.sha256(open(CKPT, "rb").read()).hexdigest() == lock["selected"]["checkpoint_sha256"], "locked checkpoint bytes changed"
cfg = json.load(open(run / "run_config.json")); T = cfg["training"]
src = run / "source"
for rel, h in json.load(open(src / "snapshot_manifest.json"))["files"].items():
    assert hashlib.sha256(open(src / rel, "rb").read()).hexdigest() == h, f"producer source {rel} changed"
sys.path[:0] = [str(src), str(src / "echojepa")]
from integrated_study import load_model, measured_forward  # noqa: E402  (producer snapshot)
from integrated_data import load_video_clip  # noqa: E402
FS = T["frame_sampling"]
out.mkdir(parents=True, exist_ok=True)
studies = {str(s["StudyInstanceUID"]): s["FileNames"] for s in json.load(open(bags))["studies"]}
if nfirst:
    studies = dict(list(studies.items())[:nfirst])
done = set()
for f in out.glob("part_*.npz"):
    done |= set(np.load(f, allow_pickle=True)["uid"].tolist())
jobs = [(u, f[:12]) for u, f in studies.items() if u not in done]
print(f"{arm} epoch {lock['selected']['epoch']}: {len(studies)} studies, {len(done)} done, {len(jobs)} to run", flush=True)
args = SimpleNamespace(**{**T, "checkpoint": CKPT, "device": device, "train_blocks": 0})
model, _, _ = load_model(args); model.eval()
model.patched_filter = bool(T.get("patched_filter", True)); model.soft_fallback_tau = T.get("soft_fallback_tau", None)
print(f"crop planning: patched_filter={model.patched_filter} soft_fallback_tau={model.soft_fallback_tau}", flush=True)


class D(torch.utils.data.Dataset):
    def __len__(self): return len(jobs)
    def __getitem__(self, i): return jobs[i][0], [load_video_clip(f, sampling=FS) for f in jobs[i][1]]


buf = {"uid": [], "sev": [], "lesion": [], "study": [], "occluded": []}
part = len(list(out.glob("part_*.npz")))
def flush():
    global part, buf
    if buf["uid"]:
        np.savez(out / f"part_{part:04d}.npz", uid=np.array(buf["uid"]), sev=np.stack(buf["sev"]), lesion=np.stack(buf["lesion"]),
                 study=np.stack(buf["study"]), occluded=np.stack(buf["occluded"]), groups=np.array(model.groups))
        part += 1; buf = {k: [] for k in buf}
for i, (uid, clips) in enumerate(torch.utils.data.DataLoader(D(), batch_size=None, num_workers=4, prefetch_factor=2)):
    assert uid == jobs[i][0], "loader order differs from jobs"
    with torch.inference_mode():
        res = measured_forward(model, clips, args)
    buf["uid"].append(uid); buf["sev"].append(res["severity"].float().cpu().numpy())
    buf["lesion"].append(np.stack([res[f"lesion_{k}_probability"].float().cpu().numpy() for k in ("calcif", "thrombus", "cto")]))
    buf["study"].append(np.array([float(res[f"lesion_{k}_study_logit"].float().reshape(-1)[0]) for k in ("calcif", "thrombus", "cto")]))
    buf["occluded"].append(res["occluded_probability"].float().cpu().numpy())
    if len(buf["uid"]) == 200:
        flush(); print(f"{i + 1}/{len(jobs)}", flush=True)
flush()
z = [np.load(f, allow_pickle=True) for f in sorted(out.glob("part_*.npz"))]
uid = np.concatenate([a["uid"] for a in z]); les = np.concatenate([a["lesion"] for a in z]); G = [str(g) for g in z[0]["groups"]]
assert len(set(uid)) == len(uid) == len(studies), (len(uid), len(studies))
cols = {f"{g}_{n}": les[:, i, j] for i, n in enumerate(("calcif_binary", "thrombus", "cto")) for j, g in enumerate(G)}
st = np.concatenate([a["study"] for a in z]); occ = np.concatenate([a["occluded"] for a in z]); sev = np.concatenate([a["sev"] for a in z])
cols.update({f"study_lesion_{n}": 1 / (1 + np.exp(-st[:, i])) for i, n in enumerate(("calcif", "thrombus", "cto"))})
cols.update({f"{g}_occluded": occ[:, j] for j, g in enumerate(G)}); cols.update({f"{g}_sev_extract": sev[:, j] for j, g in enumerate(G)})
pd.DataFrame(cols, index=pd.Index(uid, name="StudyInstanceUID")).to_parquet(out / "lesions.parquet")
print("done", flush=True)
