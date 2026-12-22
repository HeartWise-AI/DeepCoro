"""Build a clean fixed-SSL encoder, fresh ARCADE cache/decoder and fresh heads.

This is preparation for the separately authorized strict physiology control.
It never trains on pressure labels, reads a pressure test prediction, reuses an
old task checkpoint, or imports a previous feature cache. All executed project
and EchoJEPA Python sources are copied before model/cache worker creation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


SSL_SHA = "a0303cae6e271363a3a57a6fd94f1b6d8a3c59a70f14fe7f9e71255e61ee6861"
SSL_PATH = "/media/data1/models/EchoJEPA/encoders/echojepa-vitl-coro-cooldown-ep60/checkpoint.pt"
COHORT_SHA = "dae79cfa55bccc143f2cd136fec894ba02ad6793c3f15a46cf43d4823b16e648"


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def snapshot_sources(out):
    source = Path(__file__).resolve().parent
    target = out / "source_snapshot"
    if target.exists():
        raise FileExistsError("Use an independent output directory; source snapshot already exists")
    step = target / "step3"
    step.mkdir(parents=True)
    modules = [Path(__file__).name, "integrated_cache.py", "integrated_train.py",
               "integrated_model.py", "integrated_data.py", "physiology_head.py"]
    for module in modules:
        shutil.copy2(source / module, step / module)
    ej = target / "echojepa" / "src"
    for p in Path("/volume/EchoJEPA/src").rglob("*.py"):
        q = ej / p.relative_to("/volume/EchoJEPA/src")
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, q)
    hashes = {str(p.relative_to(target)): digest(p) for p in sorted(target.rglob("*.py"))}
    write_json(out / "source_snapshot_hashes.json", hashes)
    return target, hashes


def pin_arcade(provenance, out, snapshot):
    sys.path.insert(0, str(snapshot / "echojepa"))
    sys.path.insert(0, str(snapshot / "step3"))
    from integrated_data import ARCADE_ROOT, arcade_records
    old = json.loads(Path(provenance).read_text())
    assert old["sample_counts"] == {"train": 1000, "val": 200, "test": 0}
    # The historical val manifest has sample-ID/path association errors while
    # its complete image-file inventory remains valid. Pin bytes by path, then
    # derive the actual image-ID mapping only from the pinned annotation JSON.
    expected = {(r["split"], str(Path(r["image_path"]).resolve())): r for r in old["records"]}
    actual, sets = [], {}
    for split in ("train", "val"):
        ann = ARCADE_ROOT / split / "annotations" / f"{split}.json"
        if digest(ann) != old["annotations"][split]["sha256"]:
            raise ValueError(f"ARCADE annotation bytes changed for {split}")
        sets[split] = set()
        for record in arcade_records(ARCADE_ROOT, split):
            ref = expected[(split, str(Path(record["image_path"]).resolve()))]
            image_sha = digest(record["image_path"])
            if image_sha != ref["image_sha256"]:
                raise ValueError("Pinned ARCADE image bytes changed")
            sets[split].add(image_sha)
            actual.append({k: record[k] for k in ("source", "split", "sample_id", "image_path")} |
                          {"image_sha256": image_sha, "target_kind": "human"})
    assert not sets["train"] & sets["val"]
    pinned = {k: v for k, v in old.items() if k not in ("records", "source_manifest_sha256")}
    pinned.update(records=actual, data_only_provenance_sha256=digest(provenance),
                  image_id_mapping_source="pinned annotation JSON, not historical cache sample metadata",
                  original_split_preserved=True, old_feature_or_task_weight_reuse=False)
    write_json(out / "arcade_data_provenance.json", pinned)
    return pinned


def command(argv, log, env):
    start = time.monotonic()
    print(json.dumps({"command": argv, "log": str(log)}), flush=True)
    with open(log, "w") as f:
        subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, env=env, check=True)
    return time.monotonic() - start


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--ssl-checkpoint", default=SSL_PATH)
    p.add_argument("--arcade-provenance", default="physiology_strict_cv_plan_v1/arcade_data_only_provenance.json")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--memory-gb", type=float, default=8)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=20261029)
    p.add_argument("--wandb", action="store_true")
    a = p.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    snapshot, source_hashes = snapshot_sources(out)
    process = dict(state="running", pid=os.getpid(), started_utc=datetime.now(timezone.utc).isoformat(),
                   argv=sys.argv, sources_sha256=digest(out / "source_snapshot_hashes.json"),
                   pressure_training_launched=False, pressure_test_read=False)
    write_json(out / "process.json", process)
    run = None
    try:
        pinned = pin_arcade(a.arcade_provenance, out, snapshot)
        import torch
        torch.set_num_threads(a.threads)
        torch.manual_seed(a.seed)
        if run is None and a.wandb:
            import wandb
            run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step3-seg-aware",
                             name=out.name, job_type="strict-ssl-preparation", config=vars(a) | {
                                 "ssl_sha256": SSL_SHA, "canonical_cohort_sha256": COHORT_SHA,
                                 "fresh_decoder": True, "fresh_task_heads": True,
                                 "ssl_unresolved_videos": 24, "ancestry_audit_complete": False,
                                 "arcade_patient_split_verified": False,
                                 "source_snapshot_sha256": process["sources_sha256"]})
            (out / "wandb_url.txt").write_text(run.url + "\n")
            process["wandb"] = run.url
            write_json(out / "process.json", process)
            print(json.dumps({"wandb": run.url}), flush=True)
        init_start = time.monotonic()
        if digest(a.ssl_checkpoint) != SSL_SHA:
            raise ValueError("SSL initializer differs from the verified fixed epoch-60 checkpoint")
        payload = torch.load(a.ssl_checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if int(payload["epoch"]) != 60:
            raise ValueError("Expected exact fixed final SSL epoch 60")
        state = {k.removeprefix("module.").removeprefix("backbone."): v
                 for k, v in payload["target_encoder"].items()}
        assert len(state) == 292 and sum(v.numel() for v in state.values()) == 303885312
        from integrated_model import load_encoder
        encoder = load_encoder(None, "cpu")
        encoder.load_state_dict(state, strict=True)
        normalized = out / "fixed_ssl_target_encoder.pt"
        torch.save({k: v.detach().clone() for k, v in encoder.state_dict().items()}, normalized)
        normalized_sha = digest(normalized)
        del encoder, payload, state
        gc.collect()
        init_seconds = time.monotonic() - init_start
        write_json(out / "initialization.json", {
            "source": str(Path(a.ssl_checkpoint).resolve()), "source_sha256": SSL_SHA,
            "source_key": "target_encoder", "fixed_epoch": 60, "validation_selected": False,
            "normalized_state": str(normalized), "normalized_state_sha256": normalized_sha,
            "strict_architecture_load": True, "n_tensors": 292, "n_elements": 303885312,
            "no_supervised_task_weight_reuse": True, "seconds": init_seconds,
            "ancestry_audit_complete": False, "unresolved_ssl_videos": 24,
            "historical_training_time_source_hashes_available": False})
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join([str(snapshot / "step3"), str(snapshot / "echojepa")])
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[key] = str(a.threads)
        cache = out / "arcade_fresh_cache"
        common = ["--device", a.device, "--memory-gb", str(a.memory_gb), "--threads", str(a.threads)]
        cache_seconds = command([sys.executable, str(snapshot / "step3/integrated_cache.py"), "arcade",
                                 "--out", str(cache), "--echojepa", str(normalized),
                                 "--splits", "train", "val", *common], out / "cache.log", env)
        meta = json.loads((cache / "manifest.json").read_text())
        assert meta["base_encoder_sha256"] == normalized_sha and meta["encoder_init_sha256"] is None
        assert len(meta["samples"]) == len(pinned["records"]) == 1200
        assert all(r["source"] == "arcade" and r["target_kind"] == "human" for r in meta["samples"])
        decoder = out / "arcade_fresh_decoder"
        train_command = [sys.executable, str(snapshot / "step3/integrated_train.py"),
                         "--manifest", str(cache / "manifest.json"), "--out", str(decoder),
                         "--epochs", str(a.epochs), "--seed", str(a.seed), "--workers", "2", *common]
        if a.wandb:
            train_command.append("--wandb")
        decoder_seconds = command(train_command, out / "decoder.log", env)
        # Fresh pooling/stenosis/pressure parameters are constructed from the
        # deterministic seed. Only this newly trained ARCADE decoder is loaded.
        from integrated_model import ALL_SEGMENTS, IntegratedStudyModel
        from physiology_head import PhysiologyHead
        torch.manual_seed(a.seed)
        model = IntegratedStudyModel(load_encoder(normalized, "cpu"), ALL_SEGMENTS, 0, 128)
        dec = torch.load(decoder / "best.pt", map_location="cpu", weights_only=False)
        assert dec["cache_metadata"]["base_encoder_sha256"] == normalized_sha
        model.mask_decoder.load_state_dict(dec["decoder"], strict=True)
        phys = dict(feature_dim=6144, geometry_dim=38, group_indices=(5, 6, 7, 8, 9, 10))
        model.physiology_head = PhysiologyHead(**phys)
        lineage = {
            "base_encoder_sha256": normalized_sha, "mil_init_sha256": None,
            "fixed_ssl_source_sha256": SSL_SHA, "fixed_ssl_epoch": 60,
            "decoder_sha256": digest(decoder / "best.pt"), "decoder_cache": {k: v for k, v in meta.items() if k != "samples"},
            "fresh_study_task_heads": True, "fresh_pressure_head": True,
            "teacher_masks_used": False, "pressure_training_complete": False,
            "validated": False, "ancestry_audit_complete": False, "unresolved_ssl_videos": 24,
            "source_snapshot_sha256": process["sources_sha256"],
            "deployment": "one shared fixed-SSL trunk, own ARCADE masks/crops; <=2 encoder calls/study"}
        bundle = out / "fresh_initial_bundle.pt"
        torch.save({"state_dict": model.state_dict(), "groups": model.groups, "decoder_width": 128,
                    "lineage": lineage, "physiology": phys, "args": vars(a)}, bundle)
        result = {"state": "complete", "initializer_seconds": init_seconds, "cache_seconds": cache_seconds,
                  "decoder_seconds": decoder_seconds, "total_seconds": time.monotonic() - start,
                  "bundle": str(bundle), "bundle_sha256": digest(bundle),
                  "selected_decoder_epoch": dec["epoch"],
                  "selected_val_distal_class_dice": dec["best_val_distal_dice"],
                  "cache_manifest_sha256": digest(cache / "manifest.json"),
                  "decoder_wandb": (decoder / "wandb_url.txt").read_text().strip() if a.wandb else None,
                  "pressure_cv_launched": False, "source_hashes_unchanged": all(digest(snapshot / k) == v for k, v in source_hashes.items())}
        assert result["source_hashes_unchanged"]
        write_json(out / "result.json", result)
        if run:
            import wandb
            run.summary.update(result)
            run.log({"arcade/selected_val_masks": wandb.Image(str(decoder / "val_mask_overlays.png")),
                     "cache/seconds": cache_seconds, "decoder/seconds": decoder_seconds})
            artifact = wandb.Artifact(out.name + "-sources", type="source")
            artifact.add_dir(str(snapshot))
            for name in ("source_snapshot_hashes.json", "arcade_data_provenance.json", "initialization.json", "result.json"):
                artifact.add_file(str(out / name))
            run.log_artifact(artifact)
        process.update(result, completed_utc=datetime.now(timezone.utc).isoformat())
        print(json.dumps(result, indent=2), flush=True)
    except Exception as error:
        process.update(state="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        write_json(out / "process.json", process)
        if run:
            run.finish(exit_code=0 if process["state"] == "complete" else 1)


if __name__ == "__main__":
    main()
