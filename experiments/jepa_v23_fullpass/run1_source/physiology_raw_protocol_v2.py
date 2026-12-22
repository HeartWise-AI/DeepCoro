"""Freeze shared readable bags and evaluate saved pressure epochs on raw val.

The prior unprobed raw protocol stays intact. This version applies common,
independently confirmed unreadability exclusions BEFORE the same filename cap.
The single supplemental pressure-test study is independently probed; test
inference is never performed by this utility.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd

COHORT_SHA = "dae79cfa55bccc143f2cd136fec894ba02ad6793c3f15a46cf43d4823b16e648"
VAL_INVENTORY_SHA = "b1d8ac27fa36c613df1289021c972d2f187871f1a0bbcd95cf8b412e922a79b9"
TEST_SUPPLEMENT_SHA = "ac233c83f43b27ce699fb58d836468bf5377c013481b174647acd12c57e41c8e"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hashed_strings(values):
    return hashlib.sha256("\n".join(sorted(map(str, values))).encode()).hexdigest()


def write_json(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def make_execution_snapshot(out):
    source = Path(__file__).resolve().parent
    target = out / "execution_snapshot"
    target.mkdir()
    step = target / "step3"
    step.mkdir()
    # Snapshot transitive local imports too, not just the entrypoint. Workers
    # and every epoch evaluate from these immutable copies.
    for p in source.glob("*.py"):
        shutil.copy2(p, step / p.name)
    for p in Path("/volume/EchoJEPA/src").rglob("*.py"):
        q = target / "echojepa/src" / p.relative_to("/volume/EchoJEPA/src")
        q.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, q)
    hashes = {str(p.relative_to(target)): sha(p) for p in sorted(target.rglob("*.py"))}
    write_json(out / "execution_source_hashes.json", hashes)
    return target, hashes


def prepare(args):
    from integrated_inputs import with_frozen_input_bags
    out = Path(args.protocol).resolve()
    if (out / "manifest.json").exists():
        raise FileExistsError("A complete raw input protocol is immutable; choose a new directory")
    out.mkdir(parents=True, exist_ok=True)
    prior = Path(args.prior_protocol).resolve()
    old = json.loads((prior / "manifest.json").read_text())
    assert old["canonical_identity_manifest_sha256"] == COHORT_SHA and old["max_views"] == 12
    val_path = Path(args.val_bags).resolve()
    val = json.loads(val_path.read_text())
    assert val["readability_inventory_sha256"] == VAL_INVENTORY_SHA
    test_path, supplement_path = Path(args.test_bags).resolve(), Path(args.test_supplement).resolve()
    test, supplement = json.loads(test_path.read_text()), json.loads(supplement_path.read_text())
    assert sha(supplement_path) == TEST_SUPPLEMENT_SHA
    assert supplement["extends_shared_manifest_sha256"] == sha(test_path)
    assert supplement["n_all_empty_studies"] == 0 and not supplement["test_model_inference_performed"]
    assert test["canonical_cohort_sha256"] == COHORT_SHA
    mapping = {r["StudyInstanceUID"]: r["FileNames"] for r in test["studies"]}
    for row in supplement["studies"]:
        assert row["StudyInstanceUID"] not in mapping
        mapping[row["StudyInstanceUID"]] = row["FileNames"]
    test_combined = {"state": "frozen", "canonical_cohort_sha256": COHORT_SHA,
                     "input_protocol": "shared_raw_test_readable_cap12_plus_one_probed_pressure_study",
                     "readability_inventory_sha256": test["readability_inventory_sha256"],
                     "studies": [{"StudyInstanceUID": uid, "FileNames": fs} for uid, fs in sorted(mapping.items())]}
    write_json(out / "combined_test_bags.json", test_combined)
    cohorts, audits = {}, {}
    for split, bags in (("val", val_path), ("test", out / "combined_test_bags.json")):
        fixed = pd.read_parquet(prior / f"{split}_studies.parquet")
        expanded, audit = with_frozen_input_bags(fixed, bags, max_views=12, expected_cohort_sha256=COHORT_SHA)
        assert set(expanded.uid) == set(fixed.uid)
        assert expanded.patient_id_anon.equals(fixed.patient_id_anon)
        changed = sum(list(a)[:12] != list(b) for a, b in zip(fixed.files, expanded.files))
        expanded.to_parquet(out / f"{split}_studies.parquet", index=False)
        counts = expanded.files.map(len)
        cohorts[split] = {"studies": len(expanded), "patients": expanded.patient_id_anon.nunique(),
                          "uid_sha256": hashed_strings(expanded.uid), "study_rows_sha256": sha(out / f"{split}_studies.parquet"),
                          "selected_videos": int(counts.sum()), "selected_filename_sha256": hashed_strings(f for fs in expanded.files for f in fs),
                          "minimum_views": int(counts.min()), "maximum_views": int(counts.max()),
                          "changed_bags_vs_unprobed_protocol": changed, "all_empty_studies": 0}
        audits[split] = audit
    target, hashes = make_execution_snapshot(out)
    manifest = {"state": "complete", "protocol": "raw_authoritative_diagnostic_readable_cap12_v2",
                "prior_protocol_preserved": str(prior), "prior_protocol_sha256": sha(prior / "manifest.json"),
                "source_filter": "authoritative diagnostic only, common confirmed readability filter then lexicographic cap12",
                "view_classifier_filter": False, "contrast_classifier_filter": False, "stent_classifier_filter": False,
                "external_model_calls": 0, "max_views": 12, "canonical_identity_manifest_sha256": COHORT_SHA,
                "same_fixed_canonical_study_ids": True, "outcomes_used_for_inclusion": False,
                "cohorts": cohorts, "source_audits": audits,
                "shared_val_bags": str(val_path), "shared_val_bags_sha256": sha(val_path),
                "shared_val_readability_inventory_sha256": VAL_INVENTORY_SHA,
                "shared_test_bags": str(test_path), "shared_test_bags_sha256": sha(test_path),
                "test_supplement": str(supplement_path), "test_supplement_sha256": sha(supplement_path),
                "execution_snapshot": str(target), "execution_source_hashes_sha256": sha(out / "execution_source_hashes.json"),
                "execution_python_files": len(hashes), "strict_labels_sha256": old["strict_labels_sha256"],
                "ssl_exposure_audit_complete": False, "residual_unknown_ssl_videos": 24,
                "test_model_inference_performed": False, "runtime_refill_allowed": False}
    write_json(out / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


def verify_result(folder, fixed, frozen):
    marker = json.loads((folder / "frozen_evaluation.json").read_text())
    if marker != frozen:
        raise ValueError("Weights/input/source hashes differ; choose a new evaluation version")
    m = json.loads((folder / "raw_val_manifest.json").read_text())
    assert m["state"] == "complete" and m["checkpoint_sha256"] == frozen["checkpoint_sha256"]
    assert sha(m["runtime"]["prediction_path"]) == m["runtime"]["predictions_sha256"]
    expected = {r.uid: list(r.files) for r in fixed.itertuples()}
    observed = {r["StudyInstanceUID"]: r["FileNames"] for r in m["studies"]}
    assert observed == expected, "Actual ordered file lists must equal the common frozen bags"
    pred = pd.read_parquet(folder / "raw_val_wide_predictions.parquet")
    assert set(pred.index) == set(expected) and pred.index.is_unique
    complete = json.loads((folder / "raw_val_complete.json").read_text())
    assert complete["n_studies"] == len(expected)


def evaluate(args):
    protocol, training, out = Path(args.protocol).resolve(), Path(args.training_out).resolve(), Path(args.out).resolve()
    manifest = json.loads((protocol / "manifest.json").read_text())
    assert manifest["state"] == "complete" and manifest["max_views"] == 12
    fixed = pd.read_parquet(protocol / "val_studies.parquet")
    assert sha(protocol / "val_studies.parquet") == manifest["cohorts"]["val"]["study_rows_sha256"]
    runtime = json.loads((training / "manifest.json").read_text())["args"]
    source_hashes = json.loads((protocol / "execution_source_hashes.json").read_text())
    snapshot = Path(manifest["execution_snapshot"])
    assert sha(protocol / "execution_source_hashes.json") == manifest["execution_source_hashes_sha256"]
    assert all(sha(snapshot / p) == h for p, h in source_hashes.items())
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join([str(snapshot / "step3"), str(snapshot / "echojepa")])
    out.mkdir(parents=True, exist_ok=True)
    for epoch in map(int, args.epochs.split(",")):
        checkpoint = training / f"epoch_{epoch:02d}.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(f"Saved epoch checkpoint is not ready: {checkpoint}")
        folder = out / f"epoch_{epoch:02d}"
        folder.mkdir(exist_ok=True)
        frozen = dict(epoch=epoch, checkpoint_sha256=sha(checkpoint), input_protocol_sha256=sha(protocol / "manifest.json"),
                      validation_rows_sha256=sha(protocol / "val_studies.parquet"),
                      execution_sources_sha256=manifest["execution_source_hashes_sha256"], test_inference=False)
        previous = folder / "frozen_evaluation.json"
        if previous.exists() and json.loads(previous.read_text()) != frozen:
            raise ValueError("Evaluation weights/input/sources changed; preserve output and create a new version")
        if args.resume and (folder / "raw_val_complete.json").exists():
            verify_result(folder, fixed, frozen)
            continue
        write_json(previous, frozen)
        command = [sys.executable, str(snapshot / "step3/physiology_finetune_v2.py"), "evaluate",
                   "--checkpoint", str(checkpoint), "--out", str(folder), "--cohort", str(Path(args.cohort).resolve()),
                   "--evaluate-studies", str(protocol / "val_studies.parquet"), "--evaluate-prefix", "raw_val",
                   "--input-protocol-manifest", str(protocol / "manifest.json"), "--device", args.device,
                   "--memory-gb", str(args.memory_gb), "--train-blocks", "0", "--workers", "2", "--bootstrap", "1000"]
        for name in ("max_views", "crops_per_group", "full_res", "crop_res", "geometry_dim"):
            command += ["--" + name.replace("_", "-"), str(runtime[name])]
        if args.wandb:
            command.append("--wandb")
        print(json.dumps({"epoch": epoch, "command": command}), flush=True)
        with open(folder / "process.log", "w") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)
        verify_result(folder, fixed, frozen)


def select(args):
    protocol, out = Path(args.protocol).resolve(), Path(args.out).resolve()
    manifest = json.loads((protocol / "manifest.json").read_text())
    fixed = pd.read_parquet(protocol / "val_studies.parquet")
    for epoch in map(int, args.epochs.split(",")):
        folder = out / f"epoch_{epoch:02d}"
        verify_result(folder, fixed, json.loads((folder / "frozen_evaluation.json").read_text()))
    # The selection criterion is unchanged from the original frozen protocol:
    # pooled raw-val AUROC, earliest epoch tie-break; no test file inference.
    snapshot = Path(manifest["execution_snapshot"])
    sys.path.insert(0, str(snapshot / "step3"))
    from physiology_raw_input_protocol import select as original_select
    original_select(args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "evaluate", "select"))
    p.add_argument("--protocol", default="physiology_raw_input_protocol_v2")
    p.add_argument("--prior-protocol", default="physiology_raw_input_protocol_v1")
    p.add_argument("--val-bags", default="../cohorts/raw_trainval_readable_cap12_v3/val_bags.json")
    p.add_argument("--test-bags", default="../audit_20261029/raw_test_readable_cap12/manifest.json")
    p.add_argument("--test-supplement", default="../audit_20261029/raw_pressure_test_supplement_v1/manifest.json")
    p.add_argument("--cohort", default="physiology_canonical_geometry_v1")
    p.add_argument("--training-out", default="physiology_integrated_canonical_mixed_v1")
    p.add_argument("--out", default="physiology_raw_validation_v2")
    p.add_argument("--epochs", default="0,1,2")
    p.add_argument("--device", default="cuda:2")
    p.add_argument("--memory-gb", type=float, default=8)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--wandb", action="store_true")
    a = p.parse_args()
    {"prepare": prepare, "evaluate": evaluate, "select": select}[a.command](a)
