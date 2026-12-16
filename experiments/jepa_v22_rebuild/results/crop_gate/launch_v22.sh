#!/bin/bash
# v22 launcher. Usage: launch_v22.sh DEVICE [SMOKE_STEPS]   (SMOKE_STEPS: run dir integrated_v22_smoke, 1 epoch of N studies; killed
# by the caller after the training steps, before validation). REFUSES unless v22_prep/GO exists, init_v22_check.json passes and
# matches the bytes, DEVICE has >= MEM_GB+2 GB free, no v22 run is alive and the run dir does not exist.
set -euo pipefail
cd /volume/DeepCoro/experiments/step3
D=${1:?DEVICE}; SMOKE=${2:-}; V=v22_prep
[ -f $V/GO ] || { echo "V22 LAUNCH REFUSED: no $V/GO"; exit 1; }
OUT=/volume/DeepCoro/experiments/step3/integrated_v22_${SMOKE:+smoke}${SMOKE:-run1}; [ -n "$SMOKE" ] && OUT=/volume/DeepCoro/experiments/step3/integrated_v22_smoke
python3 - "$D" "$SMOKE" "$OUT" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
dev, smoke, out = sys.argv[1], sys.argv[2], sys.argv[3]; V = Path("v22_prep"); C = Path("/volume/DeepCoro/experiments/cohorts")
def refuse(m): sys.exit(f"V22 LAUNCH REFUSED: {m}")
cfg = json.loads((V/"v22_overrides.json").read_text()); root = C/cfg["cohort"]
canon = Path(json.loads((root/"manifest.json").read_text())["canonical_cohort_path"])
chk = json.loads((V/"init_v22_check.json").read_text())
if not chk["pass"] or hashlib.sha256(Path(chk["out"]).read_bytes()).hexdigest() != chk["out_sha256"]: refuse("init_v22.pt differs from its check")
ov = dict(cfg["overrides"]); ov["device"] = dev
if smoke: ov.update(epochs=1, steps_per_epoch=int(smoke), wandb=False)
need = ov["memory_gb"] * 1024 + 2048
free = int(subprocess.run(["nvidia-smi", "-i", dev.split(":")[1], "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip())
if free < need: refuse(f"{dev} has only {free} MiB free (needs {need})")
if subprocess.run(["pgrep", "-f", "integrated_v22_.*/source/train_integrated_resumable"], capture_output=True).returncode == 0: refuse("a v22 run is already running")
if Path(out).exists(): refuse(f"{out} exists")
name = "v22_smoke" if smoke else "v22"
(V/f"{name}_overrides_launch.json").write_text(json.dumps({"name": name, "rationale": "prereg_v22 (approved: see v22_prep/GO)",
    "selection_rule": cfg["selection_rule"], "overrides": ov}, indent=1))
sha = hashlib.sha256(canon.read_bytes()).hexdigest()
(V/f"{name}_launch_env").write_text(f"ROOT={root}\nCANON={canon}\nCANON_SHA={sha}\nCKPT={ov['checkpoint']}\nMASK={ov['mask_manifest']}\nSEED={cfg['seed']}\nNAME={name}\n")
PY
NAME=$([ -n "$SMOKE" ] && echo v22_smoke || echo v22); source $V/${NAME}_launch_env
python $V/src/launch_integrated_resumable.py --out "$OUT" --checkpoint "$CKPT" --mask-manifest "$MASK" \
  --cohort-manifest "$CANON" --cohort-sha256 "$CANON_SHA" --readability-root "$ROOT" \
  --arcade-audit /volume/DeepCoro/experiments/step3/integrated_mixed_cache_metadata_v2/association_audit.json \
  --seed "$SEED" --overrides $V/${NAME}_overrides_launch.json \
  --exclude-studies /volume/DeepCoro/experiments/audit_20261029/manual_review_v2/private/all_source_patient_exclusions.parquet --launch
