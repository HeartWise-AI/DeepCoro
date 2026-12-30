#!/bin/bash
# prereg_v24 / prereg_v25 launcher. Usage: launch_arm.sh ARM DEVICE [SMOKE_STEPS]   ARM: v24 | v25 | ctl. Add PREPARE_ONLY=1 to write the configuration without starting.
# Needs init_ARM.json {"checkpoint", "sha256"}. A real run also needs GO (Robert's words), 28 GB free on DEVICE, and no existing run folder.
set -euo pipefail; cd /volume/DeepCoro/experiments/step3; ARM=$1; D=$2; SMOKE=${3:-}; V=v24v25_prep; export ARM D SMOKE V PREPARE_ONLY=${PREPARE_ONLY:-}
python3 - <<'PY'
import os, json, hashlib, subprocess, sys
from pathlib import Path
arm, dev, smoke, V, prep = os.environ["ARM"], os.environ["D"], os.environ["SMOKE"], Path(os.environ["V"]), os.environ["PREPARE_ONLY"]; C = Path("/volume/DeepCoro/experiments/cohorts")
def refuse(m): sys.exit(f"LAUNCH REFUSED ({arm}): {m}")
if arm not in ("v24", "v25", "ctl"): refuse("unknown arm")
if dev.split(":")[1] == "0": refuse("GPU 0 is reserved (Robert)")
if arm == "v25" and not prep and not (V/"GO_v25").exists(): refuse("v25 is not approved (no v24v25_prep/GO_v25)")
if not smoke and not prep and not (V/"GO").exists(): refuse("no v24v25_prep/GO")
if not (V/f"init_{arm}.json").exists(): refuse(f"init_{arm}.json missing (v23 checkpoint not selected)")
init = json.loads((V/f"init_{arm}.json").read_text()); h = hashlib.sha256()
with open(init["checkpoint"], "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
if h.hexdigest() != init["sha256"]: refuse("init checkpoint sha256 differs")
root = C/("curated_v25_split21" if arm == "v25" else "curated_v21"); ov = json.load(open("v23_prep/v23_overrides_launch.json"))["overrides"]
ov.update(epochs=4, steps_per_epoch=13000, device=dev, checkpoint=init["checkpoint"], side_source=str(root/("side_lookup_v25.parquet" if arm == "v25" else "side_lookup_v21.parquet")))
if arm == "v24": ov["mask_manifest"] = init["mask_manifest"]
if smoke: ov.update(epochs=1, steps_per_epoch=int(smoke), wandb=False)
name = {"v24": "v24", "v25": "v25", "ctl": "v24v25_ctl"}[arm] + ("_smoke" if smoke else ""); out = f"/volume/DeepCoro/experiments/step3/integrated_{name}" + ("" if smoke else "_run1")
if Path(out).exists(): refuse(f"{out} exists")
free = int(subprocess.run(["nvidia-smi", "-i", dev.split(":")[1], "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout)
if not prep and free < ov["memory_gb"] * 1024 + 2048: refuse(f"{dev} has only {free} MiB free")
canon = json.loads((root/"manifest.json").read_text())["canonical_cohort_path"]
sys.path.insert(0, str(V)); import reserve_guard; n = reserve_guard.overlap([canon, *root.glob("*.parquet")])
if n: refuse(f"{n} reserved 2026 core-lab studies are in the training files (Robert 2026-12-23)")
(V/f"{name}_overrides.json").write_text(json.dumps({"name": name, "rationale": "prereg_v24 / prereg_v25 amendment A1", "selection_rule": "prereg_v23 section 5", "overrides": ov}, indent=1))
(V/f"{name}.env").write_text(f"OUT={out}\nROOT={root}\nCANON={canon}\nSHA={hashlib.sha256(Path(canon).read_bytes()).hexdigest()}\nCKPT={ov['checkpoint']}\nMASK={ov['mask_manifest']}\nNAME={name}\n")
(V/"current_env").write_text(f"{V}/{name}.env")
PY
source "$(cat $V/current_env)"
python v23_prep/src/launch_integrated_resumable.py --out "$OUT" --checkpoint "$CKPT" --mask-manifest "$MASK" --cohort-manifest "$CANON" --cohort-sha256 "$SHA" --readability-root "$ROOT" \
  --arcade-audit $PWD/integrated_mixed_cache_metadata_v2/association_audit.json --seed 25 --overrides $V/${NAME}_overrides.json \
  --exclude-studies /volume/DeepCoro/experiments/audit_20261029/manual_review_v2/private/all_source_patient_exclusions.parquet $([ -z "$PREPARE_ONLY" ] && echo --launch)
