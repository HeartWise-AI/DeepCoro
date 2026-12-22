"""Create an immutable metadata correction after pixel/target cache audits.

COCO image_id is an annotation identifier, not the PNG filename stem. Historical
cached images/targets are kept byte-for-byte; only provenance paths/checksums
are corrected using the actual annotation image mapping. No training or test
selection occurs here.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from experiment_protocol import write_json_atomic
from integrated_data import ARCADE_ROOT, arcade_records, sha256_file


def correct(manifest_path, train_audit_path, val_audit_path, out):
    original_path, out = Path(manifest_path).resolve(), Path(out).resolve()
    if (out/"manifest.json").exists():
        raise FileExistsError("Corrected metadata is immutable; choose a new version")
    audits = {"train": Path(train_audit_path).resolve(), "val": Path(val_audit_path).resolve()}
    counts = {}
    for split, path in audits.items():
        report = json.loads(path.read_text())
        expected = 1000 if split == "train" else 200
        if report.get("n") != expected or report.get("cached_image_mismatches") != 0 or report.get("cached_target_mismatches") != 0:
            raise ValueError(f"The complete {split} cached pixel/target association audit has not passed")
        counts[split] = expected
    original = json.loads(original_path.read_text())
    updated = copy.deepcopy(original)
    records = {(split, int(r["image_id"])):r for split in ("train", "val") for r in arcade_records(ARCADE_ROOT, split)}
    annotation_shas = {split:sha256_file(ARCADE_ROOT/split/"annotations"/f"{split}.json") for split in ("train", "val")}
    changed = {"train": 0, "val": 0}
    total = {"train": 0, "val": 0}
    for row in updated["samples"]:
        # Relative caches must retain their original physical location when
        # the corrected manifest moves to a separate directory.
        cache = Path(row["cache"])
        if not cache.is_absolute():
            row["cache"] = str((original_path.parent/cache).resolve())
        if row["source"] != "arcade":
            continue
        split = row["split"]
        image_id = int(row["sample_id"].rsplit("_", 1)[1])
        actual = records[(split, image_id)]
        path = Path(actual["image_path"])
        changed[split] += row.get("image_path") != str(path)
        total[split] += 1
        row.update(image_id=image_id, image_path=str(path), image_sha256=sha256_file(path),
                   annotation_sha256=annotation_shas[split],
                   provenance_association="COCO annotation image_id -> images.file_name; not numeric filename stem")
    if total != counts:
        raise ValueError("Audited ARCADE sample counts differ from the selected mixed manifest")
    summary = {"state": "complete", "cached_image_target_arrays_correct": True,
               "validation_samples_verified": counts["val"], "training_samples_verified": counts["train"],
               "old_mixed_manifest": str(original_path), "old_mixed_manifest_sha256": sha256_file(original_path),
               "audit_sources": {s:{"path": str(p), "sha256": sha256_file(p)} for s,p in audits.items()},
               "path_metadata_corrections": changed, "cache_arrays_mutated": False, "sample_order_changed": False,
               "correction": "annotation image_id is independent of filename stem; actual cached image/target arrays were already correct"}
    updated["arcade_metadata_correction"] = summary
    out.mkdir(parents=True, exist_ok=True)
    write_json_atomic(out/"manifest.json", updated)
    summary["corrected_manifest_sha256"] = sha256_file(out/"manifest.json")
    write_json_atomic(out/"association_audit.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--train-audit", required=True)
    parser.add_argument("--val-audit", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    correct(args.manifest, args.train_audit, args.val_audit, args.out)


if __name__ == "__main__":
    main()
