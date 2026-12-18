#!/bin/bash
# v23 launcher (prereg_v23). Usage: launch_v23.sh DEVICE [SMOKE_STEPS]. REFUSES unless v23_prep/GO exists, v22 is no longer running,
# integrated_v22_run1/epoch_03.pt exists and matches v23_prep/init_v23.sha256, DEVICE has >= MEM_GB+2 GB free, no v23 run is alive
# and the run dir does not exist.
set -euo pipefail
cd /volume/DeepCoro/experiments/step3
D=${1:?DEVICE}; SMOKE=${2:-}; BATCH=${3:-}; V=v23_prep
[ -f $V/GO ] || { echo "V23 LAUNCH REFUSED: no $V/GO"; exit 1; }
OUT=/volume/DeepCoro/experiments/step3/integrated_v23_${SMOKE:+smoke}${SMOKE:-run1}; [ -n "$SMOKE" ] && OUT=/volume/DeepCoro/experiments/step3/integrated_v23_smoke${BATCH:+_bs$BATCH}
python3 - "$D" "$SMOKE" "$OUT" "$BATCH" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
dev, smoke, out, batch = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]; V = Path("v23_prep"); C = Path("/volume/DeepCoro/experiments/cohorts")
def refuse(m): sys.exit(f"V23 LAUNCH REFUSED: {m}")
cfg = json.loads((V/"v23_overrides.json").read_text()); root = C/cfg["cohort"]
canon = Path(json.loads((root/"manifest.json").read_text())["canonical_cohort_path"])
if subprocess.run(["pgrep", "-f", "integrated_v22_run1/source/train_integrated_resumable"], capture_output=True).returncode == 0: refuse("v22 is still running")
init = Path(cfg["overrides"]["checkpoint"])
if not init.exists(): refuse(f"{init} missing (v22 not finished)")
want = (V/"init_v23.sha256").read_text().split()[0] if (V/"init_v23.sha256").exists() else None
if want is None or hashlib.sha256(init.read_bytes()).hexdigest() != want: refuse("init checkpoint sha256 not recorded or differs (write v23_prep/init_v23.sha256 after v22 ends)")
ov = dict(cfg["overrides"]); ov["device"] = dev
if smoke: ov.update(epochs=1, steps_per_epoch=int(smoke), wandb=False)
if batch: ov.update(study_batch_size=int(batch), graph_view_budget=6 * int(batch), memory_gb=min(44, max(ov["memory_gb"], 13 * int(batch))))  # amendment B1 speed test; optimizer_studies stays 8
need = ov["memory_gb"] * 1024 + 2048
free = int(subprocess.run(["nvidia-smi", "-i", dev.split(":")[1], "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip())
if free < need: refuse(f"{dev} has only {free} MiB free (needs {need})")
if subprocess.run(["pgrep", "-f", "integrated_v23_.*/source/train_integrated_resumable"], capture_output=True).returncode == 0: refuse("a v23 run is already running")
if Path(out).exists(): refuse(f"{out} exists")
name = ("v23_smoke" + (f"_bs{batch}" if batch else "")) if smoke else "v23"
(V/f"{name}_overrides_launch.json").write_text(json.dumps({"name": name, "rationale": "prereg_v23 (approved: see v23_prep/GO)",
    "selection_rule": cfg["selection_rule"], "overrides": ov}, indent=1))
sha = hashlib.sha256(canon.read_bytes()).hexdigest()
(V/f"{name}_launch_env").write_text(f"ROOT={root}\nCANON={canon}\nCANON_SHA={sha}\nCKPT={ov['checkpoint']}\nMASK={ov['mask_manifest']}\nSEED={cfg['seed']}\nNAME={name}\n")
PY
NAME=$([ -n "$SMOKE" ] && echo v23_smoke${BATCH:+_bs$BATCH} || echo v23); source $V/${NAME}_launch_env
python $V/src/launch_integrated_resumable.py --out "$OUT" --checkpoint "$CKPT" --mask-manifest "$MASK" \
  --cohort-manifest "$CANON" --cohort-sha256 "$CANON_SHA" --readability-root "$ROOT" \
  --arcade-audit /volume/DeepCoro/experiments/step3/integrated_mixed_cache_metadata_v2/association_audit.json \
  --seed "$SEED" --overrides $V/${NAME}_overrides_launch.json \
  --exclude-studies /volume/DeepCoro/experiments/audit_20261029/manual_review_v2/private/all_source_patient_exclusions.parquet --launch
