"""Resolve operational train/val loader failures on identical local bytes.

The v2 first-frame inventory remains immutable. A separate v3 inventory/bag
version confirms failures with independent FFMPEG, keeps all unresolved access
or decoder disagreements pending, and never changes fixed validation studies.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

import pandas as pd

from experiment_protocol import write_json_atomic
from integrated_data import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--preparation", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    source, preparation, out = map(Path, (args.source, args.preparation, args.out))
    out.mkdir(parents=True, exist_ok=True)
    if (out/"manifest.json").exists() and json.loads((out/"manifest.json").read_text()).get("state") == "frozen":
        raise ValueError("Resolved bags are immutable; choose a new version")
    original = json.loads((source/"manifest.json").read_text())
    if original["state"] != "complete":
        raise ValueError("An operational inventory must be completed before independent resolution")
    videos = {s: pd.read_parquet(preparation/f"{s}_videos.parquet") for s in ("train", "val")}
    for split in videos:
        if sha256_file(preparation/f"{split}_videos.parquet") != original["source_video_sha256"][split]:
            raise ValueError("The authoritative candidate file list changed")
    mapping = pd.concat(videos.values()).drop_duplicates("FileName").set_index("FileName").StudyInstanceUID
    inventory = pd.read_parquet(source/"readability_inventory.parquet")
    inventory["StudyInstanceUID"] = inventory.FileName.map(mapping)
    if inventory.StudyInstanceUID.isna().any() or inventory.FileName.duplicated().any():
        raise ValueError("Readability inventory does not have one authoritative study per file")
    # Reuse the independently reviewed test policy, without importing any model
    # or source video bytes into the eventual training inference path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"audit_20261029"))
    from resolve_test_probe_failures import resolve
    failed = inventory.loc[~inventory.readable].to_dict("records")
    if sum(row["size_bytes"] for row in failed) > 256*1024**2:
        raise ValueError("Failed bytes exceed the bounded local-copy budget")
    started = time.monotonic()
    state = {"state": "resolving", "source_inventory_sha256": sha256_file(source/"readability_inventory.parquet"),
             "source_operational_manifest_sha256": sha256_file(source/"manifest.json"),
             "canonical_cohort_sha256": original["canonical_cohort_sha256"], "policy": original["policy"],
             "operational_repeated_failure_count": len(failed), "source_video_sha256": original["source_video_sha256"]}
    write_json_atomic(out/"manifest.json", state)
    # Serial bounded-size reads avoid a pileup of parallel NFS accesses. A read
    # failure is unresolved; it never becomes an exclusion by elapsed time.
    for index, row in enumerate(failed, 1):
        try:
            row["_local_bytes"] = Path(row["FileName"]).read_bytes()
        except OSError as exc:
            row["_access_error"] = type(exc).__name__
        if index % 1000 == 0:
            print(json.dumps({"local_copies": index, "total": len(failed)}), flush=True)
    resolved = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, result in enumerate(pool.map(resolve, failed), 1):
            resolved.append(result)
            if index % 500 == 0:
                print(json.dumps({"resolved": index, "total": len(failed),
                                  "resolution_counts": pd.Series([r["resolution"] for r in resolved]).value_counts().to_dict(),
                                  "seconds": time.monotonic()-started}), flush=True)
    good = inventory.loc[inventory.readable].copy()
    good["resolution"] = "prior_positive_evidence"
    final = pd.concat([good, pd.DataFrame(resolved)], ignore_index=True).sort_values(["StudyInstanceUID", "FileName"]).reset_index(drop=True)
    final.to_parquet(out/"inventory_resolved.parquet", index=False)
    confirmed = final.resolution.str.startswith("confirmed_")
    unresolved = ~final.readable & ~confirmed
    summary = {**state, "state": "unresolved" if unresolved.any() else "frozen", "total_videos": len(final),
               "readable_videos": int(final.readable.sum()), "confirmed_failed_videos": int(confirmed.sum()),
               "unresolved_videos": int(unresolved.sum()), "resolution_counts": final.resolution.value_counts().to_dict(),
               "inventory_sha256": sha256_file(out/"inventory_resolved.parquet"),
               "failure_confirmation": "identical local bytes; independent completed FFMPEG first-frame decode confirms zero frames or malformed stream; timeout/access/disagreement stays unresolved",
               "seconds": time.monotonic()-started}
    if unresolved.any():
        final.loc[unresolved].to_parquet(out/"unresolved_videos.parquet", index=False)
        write_json_atomic(out/"manifest.json", summary)
        raise RuntimeError("Unresolved access/decoder disagreement blocks bag freezing")
    final.loc[confirmed].to_parquet(out/"failed_video_inventory.parquet", index=False)
    failure_sha = sha256_file(out/"failed_video_inventory.parquet")
    readable = set(final.loc[final.readable, "FileName"])
    splits = {}
    for split, source_videos in videos.items():
        labels = pd.read_parquet(preparation/f"{split}_study_labels.parquet")
        verified = source_videos[source_videos.FileName.isin(readable)].sort_values(["StudyInstanceUID", "FileName"])
        selected = verified.groupby("StudyInstanceUID", group_keys=False).head(12)
        bags = selected.groupby("StudyInstanceUID").FileName.apply(list)
        labels["files"] = labels.uid.map(bags).map(lambda x: x if isinstance(x, list) else [])
        empty = labels.files.map(len).eq(0)
        labels.to_parquet(out/f"{split}_studies.parquet", index=False)
        selected.to_parquet(out/f"{split}_videos.parquet", index=False)
        bag_manifest = {"state": "frozen", "manifest_kind": "readability_frozen_raw_bags", "version": 3,
                        "input_protocol": "raw_diagnostic_readable_cap12_v3", "split": split,
                        "canonical_cohort_sha256": original["canonical_cohort_sha256"], "readability_policy": original["policy"],
                        "readability_inventory_sha256": summary["inventory_sha256"], "failed_inventory_sha256": failure_sha,
                        "failure_confirmation": summary["failure_confirmation"],
                        "all_empty_study_uids": labels.loc[empty, "uid"].tolist(),
                        "studies": [{"StudyInstanceUID": r.uid, "FileNames": r.files} for r in labels.itertuples()]}
        write_json_atomic(out/f"{split}_bags.json", bag_manifest)
        splits[split] = {"fixed_studies": len(labels), "represented_studies": int((~empty).sum()),
                         "all_empty_study_uids": labels.loc[empty, "uid"].tolist(), "verified_candidate_videos": len(verified),
                         "selected_cap12_videos": len(selected), "patients_represented": int(labels.loc[~empty, "patient_id_anon"].nunique()),
                         "study_table_sha256": sha256_file(out/f"{split}_studies.parquet"),
                         "bag_manifest_sha256": sha256_file(out/f"{split}_bags.json"),
                         "selected_videos_sha256": sha256_file(out/f"{split}_videos.parquet")}
    summary.update(splits=splits, failed_inventory_sha256=failure_sha, version=3)
    write_json_atomic(out/"manifest.json", summary)
    print(json.dumps({k:v for k,v in summary.items() if k != "splits"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
