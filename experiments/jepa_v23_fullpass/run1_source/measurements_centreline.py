"""CPU LAD centreline width/stenosis proxies from already cached mask maps.

These are 2-D segmentation-derived proxies, not validated QCA/QFR. Calibrated
millimetres are saved only when all source calibration fields are available;
dimensionless ratios are used for prediction. No guessed pixel spacing is used.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import multiprocessing as mp
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize


LAD = (6, 7, 8)
FEATURES = [
    "length_norm", "diameter_norm", "diameter_p10_norm", "diameter_p90_norm",
    "stenosis_max", "stenosis_p95", "lesion30_fraction", "lesion50_fraction",
    "longest30_fraction", "longest50_fraction", "resistance_ratio", "resistance_excess",
    "tortuosity", "taper_ratio", "downstream_fraction", "prox_fraction", "mid_fraction", "dist_fraction",
]


def calibrated_spacing(row, height, width):
    native = row.get("native_mm_per_px", np.nan)
    if pd.notna(native) and 0.01 < float(native) < 2.0:
        return float(native)
    try:
        spacing = row.get("ImagerPixelSpacing")
        if isinstance(spacing, str):
            spacing = ast.literal_eval(spacing)
        raw = float(np.asarray(spacing).ravel()[0])
        src_patient = float(row.get("DistanceSourceToPatient"))
        src_detector = float(row.get("DistanceSourceToDetector"))
        scale_y = float(row.get("Rows", height)) / height
        scale_x = float(row.get("Columns", width)) / width
        value = raw * src_patient / src_detector * scale_y
        if not (np.isfinite(value) and 0.01 < value < 2.0 and abs(scale_x / scale_y - 1) < 0.01):
            return np.nan
        return value
    except (ValueError, TypeError, IndexError, SyntaxError, ZeroDivisionError):
        return np.nan


def longest_path(mask):
    """Weighted 8-neighbour graph diameter of the dominant LAD component."""
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3)), iterations=1)
    components, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if not n:
        return None
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    mask = components == sizes.argmax()
    if mask.sum() < 50:
        return None
    skeleton = skeletonize(mask)
    coords = np.argwhere(skeleton)
    if len(coords) < 20:
        return None
    node = np.full(mask.shape, -1, dtype=np.int32)
    node[tuple(coords.T)] = np.arange(len(coords))
    src, dst, weights = [], [], []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        y, x = coords[:, 0] + dy, coords[:, 1] + dx
        inside = (y >= 0) & (y < mask.shape[0]) & (x >= 0) & (x < mask.shape[1])
        a = np.flatnonzero(inside)
        b = node[y[inside], x[inside]]
        ok = b >= 0
        a, b = a[ok], b[ok]
        src.extend((a, b)); dst.extend((b, a))
        weights.extend((np.full(len(a), np.hypot(dy, dx)), np.full(len(a), np.hypot(dy, dx))))
    graph = coo_matrix((np.concatenate(weights), (np.concatenate(src), np.concatenate(dst))),
                       shape=(len(coords), len(coords))).tocsr()
    first = dijkstra(graph, directed=False, indices=0)
    a = np.argmax(np.where(np.isfinite(first), first, -1))
    distance, previous = dijkstra(graph, directed=False, indices=a, return_predecessors=True)
    b = np.argmax(np.where(np.isfinite(distance), distance, -1))
    path = [b]
    while path[-1] != a:
        p = int(previous[path[-1]])
        if p < 0:
            return None
        path.append(p)
    path = coords[np.asarray(path[::-1])]
    return path if len(path) >= 20 else None


def longest_run_fraction(condition, ds):
    labels, n = ndimage.label(condition)
    if not n:
        return 0.0
    return float(max(ndimage.sum(ds, labels, range(1, n + 1))) / max(ds.sum(), 1e-6))


def profile(lab, sten=None, agreement=None):
    path = longest_path(np.isin(lab, LAD))
    if path is None:
        return None
    classes = lab[tuple(path.T)]
    edge = max(3, len(path) // 10)
    if np.mean(classes[:edge]) > np.mean(classes[-edge:]):
        path = path[::-1].copy()
        classes = classes[::-1].copy()
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    # Width to the entire segmented tree background avoids artificial narrowing
    # at prox/mid/dist label boundaries. Branch overlaps remain a known limitation.
    raw = 2 * ndimage.distance_transform_edt(lab > 0)[tuple(path.T)]
    smoothed = ndimage.gaussian_filter1d(ndimage.median_filter(raw, size=7), sigma=1.0)
    # Exclude skeleton endpoints, whose terminal cap is narrower by construction.
    trim = min(max(3, len(path) // 20), (len(path) - 12) // 2)
    path, classes, s, diam = path[trim:-trim], classes[trim:-trim], s[trim:-trim], smoothed[trim:-trim]
    s = s - s[0]
    if s[-1] < 20 or np.median(diam) < 2:
        return None
    window = max(15, (len(diam) // 3) | 1)
    reference = ndimage.percentile_filter(diam, percentile=80, size=window, mode="nearest")
    reference = np.maximum(ndimage.gaussian_filter1d(reference, sigma=max(2, window / 8)), diam)
    relative = np.clip(diam / np.maximum(reference, 1), 0.05, 1)
    stenosis = 1 - relative
    ds = np.r_[np.diff(s), np.median(np.diff(s))]
    loss = np.clip(relative ** -4, 1, 10000)
    j = int(np.argmax(stenosis))
    shape_scale = max(lab.shape)
    channel = np.zeros(len(path)) if sten is None else sten[tuple(path.T)].astype(float) / 255
    agree = np.ones(len(path)) if agreement is None else agreement[tuple(path.T)].astype(float) / 255
    f = dict(
        length_norm=float(s[-1] / shape_scale), diameter_norm=float(np.median(diam) / shape_scale),
        diameter_p10_norm=float(np.percentile(diam, 10) / shape_scale), diameter_p90_norm=float(np.percentile(diam, 90) / shape_scale),
        stenosis_max=float(stenosis.max()), stenosis_p95=float(np.percentile(stenosis, 95)),
        lesion30_fraction=float(np.average(stenosis >= .30, weights=ds)),
        lesion50_fraction=float(np.average(stenosis >= .50, weights=ds)),
        longest30_fraction=longest_run_fraction(stenosis >= .30, ds), longest50_fraction=longest_run_fraction(stenosis >= .50, ds),
        resistance_ratio=float(np.log1p(np.average(loss, weights=ds))),
        resistance_excess=float(np.log1p(np.average(loss - 1, weights=ds))),
        tortuosity=float(s[-1] / max(np.linalg.norm(path[-1] - path[0]), 1)),
        taper_ratio=float(np.median(diam[-max(3, len(diam) // 10):]) / max(np.median(diam[:max(3, len(diam) // 10)]), 1)),
        downstream_fraction=float((s[-1] - s[j]) / s[-1]),
        sten_channel_max=float(channel.max()), sten_channel_p95=float(np.percentile(channel, 95)),
        agreement_mean=float(agree.mean()), prox_fraction=float(np.mean(classes == 6)),
        mid_fraction=float(np.mean(classes == 7)), dist_fraction=float(np.mean(classes == 8)),
    )
    minimum = int(np.argmin(diam))
    return f, dict(path=path, s=s, diameter=diam, reference=reference, stenosis=stenosis,
                   lesion_index=j, diameter_min=float(diam[minimum]), reference_at_min=float(reference[minimum]),
                   diameter_at_lesion=float(diam[j]), reference_at_lesion=float(reference[j]))


def worker(job):
    row, filename = job
    try:
        with np.load(filename) as z:
            lab, sten, agreement, frames = z["lab"], z["sten"], z["agree"], z["frame_idx"]
        mmpx = calibrated_spacing(row, lab.shape[-2], lab.shape[-1])
        rows = []
        for j in range(len(lab)):
            p = profile(lab[j], sten[j], agreement[j])
            if p is None:
                continue
            features, data = p
            rows.append(dict(FileName=row["FileName"], StudyInstanceUID=row["StudyInstanceUID"],
                             frame=int(frames[j]), map_file=str(filename), map_frame=j, mm_per_px=mmpx,
                             calibration_source="native_DICOM_feature_metadata" if pd.notna(row.get("native_mm_per_px")) else "export_metadata" if np.isfinite(mmpx) else "unknown",
                             minimum_lumen_diameter_mm=data["diameter_min"] * mmpx,
                             reference_diameter_mm=data["reference_at_min"] * mmpx,
                             lumen_diameter_at_max_narrowing_mm=data["diameter_at_lesion"] * mmpx,
                             reference_at_max_narrowing_mm=data["reference_at_lesion"] * mmpx,
                             lesion30_length_mm=features["lesion30_fraction"] * data["s"][-1] * mmpx,
                             downstream_length_mm=features["downstream_fraction"] * data["s"][-1] * mmpx,
                             **features))
        return rows, dict(FileName=row["FileName"], ok=True, measured_frames=len(rows))
    except Exception as exc:
        return [], dict(FileName=row["FileName"], ok=False, error=f"{type(exc).__name__}: {exc}"[:200])


def plot_examples(frame_features, labels, out):
    # Select a fixed mixture from development only; test results never guide QC.
    train = frame_features[frame_features.StudyInstanceUID.isin(labels.loc[labels.Split.ne("test"), "StudyInstanceUID"])]
    if train.empty:
        return
    train = train.sort_values(["stenosis_max", "FileName", "frame"]).drop_duplicates("FileName")
    picked = train.iloc[np.linspace(0, max(0, len(train) - 1), min(6, len(train)), dtype=int)]
    fig, axes = plt.subplots(len(picked), 2, figsize=(12, 3.1 * len(picked)), squeeze=False)
    for (left, right), row in zip(axes, picked.itertuples()):
        with np.load(row.map_file) as z:
            j = int(row.map_frame); img, lab, sten, agree = z["img"][j], z["lab"][j], z["sten"][j], z["agree"][j]
        f, p = profile(lab, sten, agree)
        left.imshow(img, cmap="gray"); overlay = np.ma.masked_where(~np.isin(lab, LAD), lab)
        left.imshow(overlay, alpha=.30, cmap="autumn", vmin=5, vmax=9)
        path, lesion = p["path"], p["lesion_index"]
        left.plot(path[:, 1], path[:, 0], color="cyan", linewidth=1)
        left.scatter(path[lesion, 1], path[lesion, 0], color="red", s=28)
        left.set_axis_off(); left.set_title(f"Development mask width proxy; max narrowing {100*f['stenosis_max']:.0f}%", fontsize=9)
        scale = row.mm_per_px if np.isfinite(row.mm_per_px) else 1
        unit = "mm" if np.isfinite(row.mm_per_px) else "pixels (uncalibrated)"
        right.plot(p["s"] * scale, p["diameter"] * scale, label="Smoothed mask width")
        right.plot(p["s"] * scale, p["reference"] * scale, linestyle="--", label="Local reference")
        right.axvline(p["s"][lesion] * scale, color="red", alpha=.6, label="Maximum narrowing")
        right.set(xlabel=f"Centreline distance, {unit}", ylabel=f"Width, {unit}"); right.legend(fontsize=7)
    fig.suptitle("LAD 2-D centreline proxies from ensemble masks — unvalidated measurements", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .98)); fig.savefig(out / "centreline_profiles.png", dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="physiology_geometry_v1")
    ap.add_argument("--map-dirs", nargs="+", default=["feats_v1_phys", "feats_v1_pilot", "feats_v1_val", "feats_v1_test"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args(); out = Path(args.cohort); t0 = time.time()
    run = None
    if args.wandb:
        import wandb
        git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step4-measurements",
                         name="lad-centreline-measurements-v1", dir=str(out),
                         config=dict(map_dirs=args.map_dirs, workers=args.workers, limit=args.limit, git_deepcoro=git,
                                     code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                     labels_sha256=hashlib.sha256((out / "strict_labels.parquet").read_bytes()).hexdigest(),
                                     deployment_eligible=False, geometry_is_validated_qca=False))
        (out / "measurement_wandb_url.txt").write_text(run.url + "\n")
    videos = pd.read_parquet(out / "diagnostic_left_videos.parquet")
    labels = pd.read_parquet(out / "strict_labels.parquet")
    lookup = {}
    native_geometry = []
    for directory in args.map_dirs:
        lookup.update({p.stem: p for p in (Path(directory) / "maps").glob("*.npz")})
        for shard in Path(directory).glob("features_shard*.parquet"):
            native_geometry.append(pd.read_parquet(shard, columns=["FileName", "mm_per_px"]).drop_duplicates())
    if native_geometry:
        native = pd.concat(native_geometry).dropna(subset=["mm_per_px"]).groupby("FileName").mm_per_px.median()
        videos["native_mm_per_px"] = videos.FileName.map(native)
    jobs = []
    for row in videos.to_dict("records"):
        stem = Path(row["FileName"]).name.replace(".dcm.avi", "")
        if stem in lookup:
            jobs.append((row, lookup[stem]))
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"Cached-map jobs: {len(jobs)} of {len(videos)} videos; workers={args.workers}", flush=True)
    rows, statuses = [], []
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for n, (features, status) in enumerate(pool.imap(worker, jobs, chunksize=4), 1):
            rows.extend(features); statuses.append(status)
            if n % 200 == 0:
                print(f"{n}/{len(jobs)} videos, {len(rows)} profiles, {time.time()-t0:.1f}s", flush=True)
    frames = pd.DataFrame(rows); status = pd.DataFrame(statuses)
    suffix = "_smoke" if args.limit else ""
    frames.to_parquet(out / f"centreline_frames{suffix}.parquet", index=False)
    status.to_parquet(out / f"centreline_status{suffix}.parquet", index=False)
    if not frames.empty:
        study = frames.groupby("StudyInstanceUID")[FEATURES].agg(["median", lambda x: x.quantile(.90)])
        study.columns = [f"{k}_{'p90' if str(a).startswith('<lambda') else a}" for k, a in study.columns]
        study["n_measured_videos"] = frames.groupby("StudyInstanceUID").FileName.nunique()
        study["n_measured_frames"] = frames.groupby("StudyInstanceUID").size()
        study.to_parquet(out / f"centreline_study{suffix}.parquet")
        plot_examples(frames, labels, out)
    info = dict(videos_requested=len(videos), cached_videos=len(jobs), profiles=len(frames),
                studies=int(frames.StudyInstanceUID.nunique()) if len(frames) else 0,
                calibrated_profiles=int(frames.mm_per_px.notna().sum()) if len(frames) else 0,
                elapsed_seconds=time.time()-t0, workers=args.workers,
                inference_lineage="cached external segmentation ensemble; not deployment eligible until reproduced by integrated model masks",
                measurement_validation="2-D segmentation width proxy; no manual QCA/centreline ground truth available",
                calibration_provenance="extract.py stores mm_per_px=mmpx (raw native-DICOM value, NaN if unavailable), although its original geometry uses mmpx_used=.2 fallback. This experiment recomputes geometry from masks and never uses fallback-scaled original dimensions.",
                physically_calibrated_fallback=False)
    (out / f"measurement_summary{suffix}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2), flush=True)
    if run:
        import wandb
        run.log({"centreline_profiles":wandb.Image(str(out / "centreline_profiles.png")),
                 "measured_studies":info["studies"], "profiles":info["profiles"],
                 "calibrated_profiles":info["calibrated_profiles"], "elapsed_seconds":info["elapsed_seconds"]})
        run.summary.update(info); print(run.url, flush=True); run.finish()


if __name__ == "__main__":
    main()
