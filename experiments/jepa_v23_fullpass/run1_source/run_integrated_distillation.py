"""Finish the existing pilot's soft cache, audit lineage, and train the decoder.

This launcher never touches the four MIL5 workers. It waits only for the exact
cache PID/start-time recorded by its own cache job. It does not scale beyond the
existing pilot or infer that the missing corrected-reference gate has passed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time


def wait_for_cache(cache: Path, timeout: float):
    started = time.monotonic()
    while not (cache / "cache_stats.json").exists():
        state_path = cache / "cache_process.json"
        if not state_path.exists():
            raise RuntimeError("Cache is incomplete and has no process manifest")
        process = json.loads(state_path.read_text())
        try:
            fields = Path(f"/proc/{process['pid']}/stat").read_text().split()
        except FileNotFoundError:
            raise RuntimeError(f"Cache worker PID {process['pid']} exited before completion; inspect its log") from None
        if fields[21] != str(process["start_ticks"]) or fields[2] == "Z":
            raise RuntimeError("Cache worker stopped or its PID was reused; incomplete cache will not be trained")
        if time.monotonic()-started > timeout:
            raise TimeoutError("Timed out waiting for the existing pilot cache")
        time.sleep(10)
    stats = json.loads((cache / "cache_stats.json").read_text())
    manifest = json.loads((cache / "manifest.json").read_text())
    if len(manifest["samples"]) != stats["samples"]:
        raise RuntimeError("Cache manifest is incomplete")
    if any(r["split"] != "train" or r.get("target_kind") != "soft" for r in manifest["samples"]):
        raise RuntimeError("Pilot distillation expects train-only real soft teacher targets")
    return stats


def run(command, retries=1):
    for attempt in range(retries):
        print(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "attempt": attempt,
                          "command": command}), flush=True)
        result = subprocess.run(command)
        print(json.dumps({"exit_code": result.returncode, "attempt": attempt}), flush=True)
        if result.returncode == 0:
            return
        if result.returncode not in (-11, 139) or attempt+1 == retries:
            raise subprocess.CalledProcessError(result.returncode, command)
        # Known native-library startup fault, retry the identical configuration.
        # This sleep is inside a background worker, not a blocking tool call.
        time.sleep(45)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-cache", default="integrated_pilot_soft_v1")
    p.add_argument("--arcade-manifest", default="integrated_arcade_v1/manifest.json")
    p.add_argument("--mixed-cache", default="integrated_mixed_cache_v1")
    p.add_argument("--checkpoint", default="integrated_decoder_arcade_v1/best.pt")
    p.add_argument("--out", default="integrated_decoder_mixed_v1")
    p.add_argument("--device", default="cuda:3")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--wait-seconds", type=float, default=7200)
    p.add_argument("--bundle-out", default="integrated_bundle_mixed_v1")
    a = p.parse_args()
    stats = wait_for_cache(Path(a.pilot_cache), a.wait_seconds)
    print(json.dumps({"completed_pilot_cache": stats}), flush=True)
    run([sys.executable, "integrated_cache.py", "audit", "--manifest", f"{a.pilot_cache}/manifest.json",
         "--maps", "feats_v1_pilot", "--videos", "../step2/pilot_videos.parquet"])
    run([sys.executable, "integrated_cache.py", "merge", "--manifests", a.arcade_manifest,
         f"{a.pilot_cache}/manifest.json", "--out", a.mixed_cache])
    run([sys.executable, "integrated_train.py", "--manifest", f"{a.mixed_cache}/manifest.json", "--checkpoint", a.checkpoint,
         "--out", a.out, "--device", a.device, "--epochs", str(a.epochs), "--batch-size", "8", "--width", "128",
         "--lr", "0.0001", "--distal-weight", "3", "--distill-weight", "1", "--cldice-weight", "0.1",
         "--workers", "2", "--threads", "4", "--memory-gb", "8", "--wandb"], retries=3)
    run([sys.executable, "integrated_study.py", "export", "--decoder", f"{a.out}/best.pt",
         "--mil-init", "ft_all18w_c/best.pt", "--out", a.bundle_out, "--device", "cpu", "--physiology"])
    print("INTEGRATED_DISTILLATION_DONE", flush=True)


if __name__ == "__main__":
    main()
