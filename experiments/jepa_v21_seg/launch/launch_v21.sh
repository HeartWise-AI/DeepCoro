#!/bin/bash
# v21 launcher (GOAL.md step 9). Usage: launch_v21.sh ARM DEVICE   ARM = NEW | CTL | DESC.  NOT RUN (prepared 2026-12-15).
# REFUSES unless: v21_prep/GO exists (written only after Robert approves prereg_v21; this script never creates it);
# the cohort (curated_v21 + its canonical cohort, for NEW / CTL) exists; the NEW warm start matches warmstart_check.json;
# DEVICE has >= 22 GB free; no v21 run of this arm is alive; the run dir does not exist.
set -euo pipefail
cd /volume/DeepCoro/experiments/step3
ARM=${1:?ARM}; D=${2:?DEVICE}; V=v21_prep
[ -f $V/GO ] || { echo "V21 LAUNCH REFUSED: no $V/GO (prereg not approved)"; exit 1; }
python3 - "$ARM" "$D" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
arm, dev = sys.argv[1], sys.argv[2]; V = Path("v21_prep"); C = Path("/volume/DeepCoro/experiments/cohorts")
def refuse(m): sys.exit(f"V21 LAUNCH REFUSED: {m}")
cfg = json.loads((V/"v21_overrides.json").read_text())
if arm not in cfg["arms"]: refuse(f"unknown arm {arm}")
a = cfg["arms"][arm]; root = C/a["cohort"]
if not (root/"manifest.json").exists(): refuse(f"cohort {root} not built")
canon = C/"canonical_v1.parquet" if a["cohort"] == "curated_v16" else Path(json.loads((root/"manifest.json").read_text()).get("canonical_cohort_path", "MISSING"))
if not canon.exists(): refuse("canonical cohort for curated_v21 missing (manifest.json canonical_cohort)")
if arm == "NEW":
    chk = json.loads((V/"warmstart/warmstart_check.json").read_text()); h = hashlib.sha256(Path(chk["out"]).read_bytes()).hexdigest()
    if not chk["pass"] or h != chk["out_sha256"]: refuse("NEW warm start bytes differ from warmstart_check.json")
free = int(subprocess.run(["nvidia-smi", "-i", dev.split(":")[1], "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip())
if free < 22000: refuse(f"{dev} has only {free} MiB free (needs 22,000: memory_gb 20 + margin)")
if subprocess.run(["pgrep", "-f", f"integrated_v21_{arm}_run1/source/train_integrated_resumable"], capture_output=True).returncode == 0: refuse(f"v21 {arm} already running")
ov = {"name": f"v21_{arm}", "rationale": "prereg_v21 (approved: see v21_prep/GO)", "selection_rule": cfg["selection_rule"],
      "overrides": {**cfg["common"], **a["overrides"], "device": dev}}
(V/f"v21_{arm}_overrides_launch.json").write_text(json.dumps(ov, indent=1))
sha = hashlib.sha256(canon.read_bytes()).hexdigest()
(V/f"v21_{arm}_launch_env").write_text(f"ROOT={root}\nCANON={canon}\nCANON_SHA={sha}\nCKPT={a['overrides']['checkpoint']}\nMASK={a['overrides']['mask_manifest']}\nSEED={cfg['seed']}\n")
PY
source $V/v21_${ARM}_launch_env
OUT=/volume/DeepCoro/experiments/step3/integrated_v21_${ARM}_run1
[ -e "$OUT" ] && { echo "V21 LAUNCH REFUSED: $OUT exists"; exit 1; }
python $V/src/launch_integrated_resumable.py --out "$OUT" --checkpoint "$CKPT" --mask-manifest "$MASK" \
  --cohort-manifest "$CANON" --cohort-sha256 "$CANON_SHA" --readability-root "$ROOT" \
  --arcade-audit /volume/DeepCoro/experiments/step3/integrated_mixed_cache_metadata_v2/association_audit.json \
  --seed "$SEED" --overrides $V/v21_${ARM}_overrides_launch.json \
  --exclude-studies /volume/DeepCoro/experiments/audit_20261029/manual_review_v2/private/all_source_patient_exclusions.parquet --launch
