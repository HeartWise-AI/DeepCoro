"""Freeze shared train/validation raw bags using the agreed readability policy.

CPU only. Known successful full clip/token runs supply positive evidence after
a current filesystem existence check. Other videos use CPU OpenCV FFMPEG,
15-second open/read timeouts, one codec thread when supported, and one decoded
grayscale frame of positive dimensions. Failures get two attempts. Parent-side
worker deadlines also bound stalled NFS metadata calls. No outcomes or predicted
view/contrast/stent fields select inputs. Completed outputs are immutable.
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd

POLICY = {
    "version": "opencv_firstframe_v1", "backend": "CPU OpenCV CAP_FFMPEG",
    "open_timeout_ms": 15000, "read_timeout_ms": 15000, "codec_threads": "1 where supported",
    "acceptance": "filesystem file exists; capture opens; first read has positiveH/W and grayscale conversion succeeds, or prior successful full clip/token evidence plus current existence",
    "attempts_on_failure": 2, "minimum_fps_gate": False, "predicted_class_gates": False,
    "length_gate": "at least one decoded frame", "scope": "first-frame/stream or prior full-load evidence, not certification of every later frame",
}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probe(job):
    start = time.monotonic()
    path = Path(job["FileName"])
    row = {"FileName": str(path), "filename_sha256": hashlib.sha256(str(path).encode()).hexdigest(),
           "readable": False, "reason": None, "native_fps": None, "native_frames": None,
           "height": None, "width": None, "positive_evidence": job.get("positive_evidence")}
    if not path.is_file():
        row["reason"] = "missing_file"
        return row
    row["size_bytes"] = path.stat().st_size
    if job.get("positive_evidence"):
        row.update(readable=True, reason="prior_successful_full_clip_load_plus_current_exists")
        return row
    cap = None
    try:
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 15000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 15000]
        if hasattr(cv2, "CAP_PROP_N_THREADS"):
            params += [cv2.CAP_PROP_N_THREADS, 1]
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, params)
        if not cap.isOpened():
            row["reason"] = "ffmpeg_capture_not_open"
            with path.open("rb") as f:
                row["header_sha256"] = hashlib.sha256(f.read(65536)).hexdigest()
            row["probe_seconds"] = time.monotonic()-start
            return row
        row["native_fps"] = float(cap.get(cv2.CAP_PROP_FPS))
        row["native_frames"] = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        row["width"], row["height"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, frame = cap.read()
        if not ok or not isinstance(frame, np.ndarray) or frame.ndim < 2 or min(frame.shape[:2]) < 1:
            row["reason"] = "no_decoded_first_frame"
            with path.open("rb") as f:
                row["header_sha256"] = hashlib.sha256(f.read(65536)).hexdigest()
            row["probe_seconds"] = time.monotonic()-start
            return row
        if frame.ndim == 2:
            gray = frame
        elif frame.shape[-1] == 1:
            gray = frame[..., 0]
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.ndim != 2 or min(gray.shape) < 1:
            row["reason"] = "invalid_grayscale_frame"
            return row
        row.update(readable=True, reason="first_frame_grayscale_ok", height=int(gray.shape[0]), width=int(gray.shape[1]))
        return row
    except Exception as exc:
        row["reason"] = f"{type(exc).__name__}: {str(exc)[:180]}"
        return row
    finally:
        if cap is not None:
            cap.release()


def worker(connection):
    cv2.setNumThreads(1)
    while True:
        try:
            job = connection.recv()
        except EOFError:
            return
        if job is None:
            return
        connection.send(probe(job))


def evidence_index():
    pairs = [("tok_v1_trainx", "train_extra_videos.parquet"), ("tok_v1_trainy", "train_y_videos.parquet"),
             ("tok_v1_pilot", "../step2/pilot_videos.parquet"), ("tok_v1_phys", "phys_trainval_videos.parquet"),
             ("tok_v1_val", "val_videos.parquet")]
    result = {}
    for directory, videos in pairs:
        stems = {p.stem for p in (Path(directory)/"tok").glob("*.npz")}
        table = pd.read_parquet(videos, columns=["FileName"]).drop_duplicates()
        table["stem"] = table.FileName.map(lambda p:Path(p).name.replace(".dcm.avi", ""))
        counts = table.groupby("stem").FileName.nunique()
        unique = set(counts[counts == 1].index)
        for row in table[table.stem.isin(stems & unique)].itertuples():
            result[row.FileName] = str((Path(directory)/"tok"/f"{row.stem}.npz").resolve())
    return result


def run_probes(jobs, output, workers=4, hard_timeout=40):
    existing = {}
    if output.exists():
        with output.open() as f:
            for line in f:
                row = json.loads(line)
                existing[row["FileName"]] = row
    # Timeout/transport uncertainty is never promoted to a permanent exclusion.
    # Re-run unresolved accesses after recovery while retaining prior evidence.
    existing = {k:v for k,v in existing.items() if v.get("classification") != "unresolved"}
    queue = deque({**job, "attempt": 1, "history": []} for job in jobs if job["FileName"] not in existing)
    context = mp.get_context("spawn")
    slots = []
    def start_slot():
        parent, child = context.Pipe()
        process = context.Process(target=worker, args=(child,))
        process.start()
        child.close()
        return {"process": process, "pipe": parent, "job": None, "started": None}
    def stop_slot(slot):
        if slot["process"].is_alive():
            slot["process"].kill()  # exact owned worker, including blocked NFS calls
        slot["process"].join(timeout=2)
        slot["pipe"].close()
    slots = [start_slot() for _ in range(workers)]
    start, completed = time.monotonic(), len(existing)
    try:
        with output.open("a") as log:
            while queue or any(s["job"] is not None for s in slots):
                for index, slot in enumerate(slots):
                    if slot["job"] is None and queue:
                        slot["job"] = queue.popleft()
                        slot["started"] = time.monotonic()
                        slot["pipe"].send(slot["job"])
                    job = slot["job"]
                    if job is None:
                        continue
                    response = None
                    if slot["pipe"].poll():
                        try:
                            response = slot["pipe"].recv()
                        except EOFError:
                            response = {"FileName": job["FileName"], "readable": False, "reason": "probe_worker_exited"}
                    elif not slot["process"].is_alive() or time.monotonic()-slot["started"] > hard_timeout:
                        response = {"FileName": job["FileName"], "readable": False, "reason": "parent_deadline_or_worker_exit"}
                        stop_slot(slot)
                        slots[index] = start_slot()
                    if response is None:
                        continue
                    response["filename_sha256"] = hashlib.sha256(job["FileName"].encode()).hexdigest()
                    history = job["history"]+[{"attempt": job["attempt"], "reason": response["reason"],
                                                "size_bytes": response.get("size_bytes"), "header_sha256": response.get("header_sha256"),
                                                "probe_seconds": response.get("probe_seconds")}]
                    if not response["readable"] and job["attempt"] < 2:
                        queue.append({**job, "attempt": job["attempt"]+1, "history": history})
                    else:
                        response["attempts"], response["attempt_history"] = job["attempt"], history
                        response["classification"] = "readable" if response["readable"] else "unresolved"
                        if len(history) == 2 and all(x["reason"] == "missing_file" for x in history):
                            response["classification"] = "confirmed_missing_file"
                        if (len(history) == 2 and history[0]["reason"] == history[1]["reason"]
                                and response["reason"] in ("no_decoded_first_frame", "ffmpeg_capture_not_open")
                                and history[0]["header_sha256"] is not None
                                and history[0]["header_sha256"] == history[1]["header_sha256"]
                                and history[0]["size_bytes"] == history[1]["size_bytes"]
                                and all(x["probe_seconds"] is not None and x["probe_seconds"] < 10 for x in history)):
                            response["classification"] = "confirmed_repeated_read_policy_failure"
                        existing[job["FileName"]] = response
                        log.write(json.dumps(response, allow_nan=True)+"\n")
                        log.flush()
                        completed += 1
                        if completed % 1000 == 0:
                            print(json.dumps({"completed": completed, "total": len(jobs), "failed": sum(not x["readable"] for x in existing.values()),
                                              "seconds_this_attempt": time.monotonic()-start}), flush=True)
                    slots[index]["job"] = None
                time.sleep(.002)
    finally:
        for slot in slots:
            stop_slot(slot)
    return list(existing.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preparation", default="integrated_joint_canonical_raw_v1")
    p.add_argument("--out", default="../cohorts/raw_trainval_readable_cap12_v2")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--hard-timeout", type=float, default=40)
    a = p.parse_args()
    root, out = Path(a.preparation), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out/"manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()).get("state") == "complete":
        raise ValueError("Completed readability bags are immutable; choose a new version directory")
    preparation = json.loads((root/"preparation.json").read_text())
    sources = {s:pd.read_parquet(root/f"{s}_videos.parquet") for s in ("train", "val")}
    source_hashes = {s:digest(root/f"{s}_videos.parquet") for s in sources}
    if manifest_path.exists() and json.loads(manifest_path.read_text())["source_video_sha256"] != source_hashes:
        raise ValueError("Cannot resume a readability scan after its source file lists changed")
    initial = {"state": "running", "manifest_kind": "readability_audit", "policy": POLICY,
               "canonical_cohort_sha256": preparation["canonical_cohort_sha256"], "source_video_sha256": source_hashes,
               "opencv_version": cv2.__version__, "hard_worker_timeout_seconds": a.hard_timeout}
    manifest_path.write_text(json.dumps(initial, indent=2))
    evidence = evidence_index()
    filenames = sorted(set(pd.concat(sources.values()).FileName))
    jobs = [{"FileName": f, "positive_evidence": evidence.get(f)} for f in filenames]
    print(json.dumps({"files": len(jobs), "prior_full_decode_evidence": sum(bool(j["positive_evidence"]) for j in jobs),
                      "workers": a.workers}), flush=True)
    rows = run_probes(jobs, out/"probe_records.jsonl", a.workers, a.hard_timeout)
    table = pd.DataFrame(rows)
    table.to_parquet(out/"probe_inventory_current.parquet", index=False)
    unresolved = table[table.classification.eq("unresolved")]
    unresolved.to_parquet(out/"unresolved_probe_inventory.parquet", index=False)
    if len(unresolved):
        waiting = {**initial, "state": "awaiting_unresolved_access", "unresolved_videos": len(unresolved),
                   "confirmed_failed_videos": int((~table.readable & ~table.classification.eq("unresolved")).sum()),
                   "note": "No bags or permanent failed-file inventory frozen; retry unresolved transport/timeouts after recovery"}
        manifest_path.write_text(json.dumps(waiting, indent=2))
        print(json.dumps(waiting), flush=True)
        return
    table.to_parquet(out/"readability_inventory.parquet", index=False)
    table[~table.readable].to_parquet(out/"failed_video_inventory.parquet", index=False)
    readable = set(table.loc[table.readable, "FileName"])
    summaries = {}
    for split, source in sources.items():
        labels = pd.read_parquet(root/f"{split}_study_labels.parquet")
        videos = source[source.FileName.isin(readable)].sort_values(["StudyInstanceUID", "FileName"])
        selected = videos.groupby("StudyInstanceUID", group_keys=False).head(12)
        files = selected.groupby("StudyInstanceUID").FileName.apply(list)
        labels["files"] = labels.uid.map(files).map(lambda x:x if isinstance(x, list) else [])
        labels.to_parquet(out/f"{split}_studies.parquet", index=False)
        selected.to_parquet(out/f"{split}_videos.parquet", index=False)
        bags = {"state": "complete", "manifest_kind": "readability_frozen_raw_bags", "input_protocol": "raw_diagnostic_readable_cap12_v2",
                "canonical_cohort_sha256": initial["canonical_cohort_sha256"], "readability_policy": POLICY,
                "failed_inventory_sha256": digest(out/"failed_video_inventory.parquet"),
                "studies": [{"StudyInstanceUID": r.uid, "FileNames": r.files} for r in labels.itertuples()]}
        (out/f"{split}_bags.json").write_text(json.dumps(bags, indent=2))
        summaries[split] = {"fixed_studies": len(labels), "represented_studies": int(labels.files.map(len).gt(0).sum()),
                            "all_empty_study_uids": labels.loc[labels.files.map(len).eq(0), "uid"].tolist(),
                            "verified_candidate_videos": len(videos), "selected_cap12_videos": len(selected),
                            "bag_manifest_sha256": digest(out/f"{split}_bags.json"),
                            "selected_videos_sha256": digest(out/f"{split}_videos.parquet")}
    final = {**initial, "state": "complete", "failed_videos": int((~table.readable).sum()), "total_videos": len(table),
             "failed_inventory_sha256": digest(out/"failed_video_inventory.parquet"), "splits": summaries}
    manifest_path.write_text(json.dumps(final, indent=2))
    print(json.dumps(final), flush=True)


if __name__ == "__main__":
    main()
