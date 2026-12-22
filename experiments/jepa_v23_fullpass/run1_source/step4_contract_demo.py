"""CPU synthetic Step4 contracts, cost, and figures; no clinical/model inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import shutil
import time

import numpy as np
import torch

from integrated_step4 import (CLASS_MAPPING_SHA256, GEOMETRY_COLUMNS, SCHEMA, TEMPORAL_COLUMNS,
                              extract_step4, frame_geometry, temporal_measurements, tubelet_temporal_support)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def synthetic_masks():
    lab = np.zeros((224, 224), np.uint8)
    for y, classes in [(15, (1, 2, 3)), (40, (6, 7, 8)), (65, (13, 16))]:
        bounds = np.linspace(10, 215, len(classes)+1, dtype=int)
        for c, lo, hi in zip(classes, bounds[:-1], bounds[1:]):
            lab[y:y+10, lo:hi] = c
    for y, classes in [(90, (5, 9, 11)), (115, (4, 20, 15)), (140, (24, 14, 17))]:
        for c, x in zip(classes, (10, 85, 155)):
            lab[y:y+10, x:x+60] = c
    return np.tile(lab[None, None], (12, 16, 1, 1))


def figures(out, source_sha):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lab = np.zeros((128, 256), np.uint8)
    lab[54:74, 15:85] = 6; lab[54:74, 85:171] = 7; lab[54:74, 171:241] = 8
    lab[54:59, 111:141] = 0; lab[69:74, 111:141] = 0
    rows, profiles = frame_geometry(lab, return_profiles=True)
    r = next(r for r in rows if r["segment"] == "mid_lad"); p = profiles["mid_lad"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].imshow(lab, cmap="viridis", interpolation="nearest", vmin=0, vmax=8)
    axes[0].plot(p["path"][:, 1], p["path"][:, 0], "w-", linewidth=1)
    peak = p["peak"]; axes[0].plot(p["path"][peak, 1], p["path"][peak, 0], "ro")
    axes[0].set_title("Synthetic anatomical mask + path"); axes[0].axis("off")
    axes[1].plot(p["distance_px"], p["mask_width_px"], label="Mask width")
    axes[1].plot(p["distance_px"], p["reference_width_px"], "--", label="Local envelope")
    axes[1].fill_between(p["distance_px"], p["mask_width_px"], p["reference_width_px"], where=p["local_deficit"], color="orange", alpha=.5)
    axes[1].plot(p["distance_px"][peak], p["mask_width_px"][peak], "ro")
    axes[1].set_title(f"Interior local deficit {100*r['local_width_deficit_fraction']:.1f}%\nNot clinical stenosis")
    axes[1].set_xlabel("Visible path distance, pixels"); axes[1].set_ylabel("Mask width, pixels"); axes[1].legend(fontsize=7)
    masks = np.zeros((6, 128, 256), np.uint8); masks[1:, 50:60, 20:70] = 6; masks[3:, 50:60, 170:220] = 8
    provenance = dict(frame_indices=list(range(0, 60, 10)), frame_timestamps_seconds=list(range(6)),
                      frame_clock_verified=True, frame_clock_source="observed_encoded_pts")
    support = tubelet_temporal_support(6, model_source_sha256=source_sha, evidence_sha256=source_sha)
    timing = next(t for t in temporal_measurements(masks, provenance, support) if t["segment"] == "dist_lad")
    for y, name, color in [(0, "proximal_onset", "steelblue"), (1, "target_onset", "darkorange")]:
        interval = timing[name]
        axes[2].plot([interval["lower_seconds"], interval["upper_seconds"]], [y, y], linewidth=8, color=color, alpha=.7)
    axes[2].set_yticks([0, 1], ["Proximal visibility", "Distal visibility"])
    axes[2].set_ylim(-.5, 1.5); axes[2].set_xlabel("Synthetic observed frame clock, seconds")
    axes[2].set_title(f"Delay interval [{timing['delay_lower_seconds']:.1f}, {timing['delay_upper_seconds']:.1f}] s\nShared tubelet support: no point delay")
    fig.suptitle("Synthetic CPU contract demonstration only; no model/patient evaluation, QCA or TIMI validation")
    fig.tight_layout(); fig.savefig(out/"synthetic_contracts.png", dpi=130); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(); out = Path(args.out).resolve()
    if (out/"preparation.json").exists():
        raise FileExistsError("Completed preparation artifacts are immutable")
    out.mkdir(parents=True, exist_ok=True)
    here = Path(__file__).resolve().parent; repo = here.parents[1]
    source = out/"source"; source.mkdir(exist_ok=True)
    files = [here/"integrated_step4.py", here/"step4_contract_demo.py", here/"step4_adapter_plan.md",
             here/"integrated_model.py", here/"integrated_multilayer.py", repo/"tests/test_integrated_step4.py"]
    sources = {}
    for path in files:
        shutil.copy2(path, source/path.name); sources[path.name] = sha(source/path.name)
    (source/"manifest.json").write_text(json.dumps(sources, indent=2)+"\n")
    torch.set_num_threads(2); labels = synthetic_masks()
    provenance = [dict(FileName=f"synthetic_{v}.avi", native_height=512, native_width=512,
                       frame_indices=list(range(0, 160, 10)), native_fps=15.) for v in range(12)]
    benchmarks = []
    for policy, positions in [("all16_geometry", None), ("fixed3_geometry_all16_temporal", (0, 7, 15))]:
        start = time.perf_counter(); result = extract_step4(labels, provenance, geometry_frame_positions=positions)
        elapsed = time.perf_counter()-start
        benchmarks.append(dict(policy=policy, seconds=elapsed, videos=12, decoder_shape=[224, 224], output_slices=16,
                               frame_segment_records=len(result["frame_geometry"]), video_temporal_records=len(result["video_temporal"]),
                               shape=list(result["geometry"].shape), temporal_shape=list(result["temporal"].shape),
                               usable_temporal_intervals=int((result["temporal"][0, :, 3]>0).sum()),
                               peak_total_process_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,
                               sequential4647worstcase_cpu_hours=elapsed*4647/3600))
        del result
    (out/"cpu_synthetic_benchmarks.json").write_text(json.dumps(benchmarks, indent=2)+"\n")
    figures(out, sources["integrated_step4.py"])
    declaration = dict(schema=SCHEMA, state="isolated_cpu_preparation_complete", source_manifest_sha256=sha(source/"manifest.json"),
                       class_mapping_sha256=CLASS_MAPPING_SHA256, geometry_columns=GEOMETRY_COLUMNS, temporal_columns=TEMPORAL_COLUMNS,
                       inputs="synthetic masks and explicitly declared synthetic clocks only", GPU_used=False, encoder_calls=0,
                       model_or_clinical_evaluation=False, live_or_frozen_runtime_modified=False, external_cache_or_teacher_calls=0,
                       step4_certified=False, manual_reference_verified=False,
                       benchmark_sha256=sha(out/"cpu_synthetic_benchmarks.json"), figure_sha256=sha(out/"synthetic_contracts.png"),
                       future_gpu_work_queued=False, head_only_and_production_protocols_changed=False)
    (out/"preparation.json").write_text(json.dumps(declaration, indent=2)+"\n")
    print(json.dumps(dict(preparation=str(out/"preparation.json"), source_sha256=declaration["source_manifest_sha256"], benchmarks=benchmarks), indent=2))


if __name__ == "__main__":
    main()
