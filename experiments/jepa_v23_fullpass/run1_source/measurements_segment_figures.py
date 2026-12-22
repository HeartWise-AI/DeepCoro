"""Deterministic per-segment mask-width QC figures, without clinical claims."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from measurements_segment_export import segment_measurements
from integrated_model import ALL_SEGMENTS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measurements", default="measurements_segment_pilot_v1")
    p.add_argument("--wandb", action="store_true")
    a = p.parse_args()
    out = Path(a.measurements)
    rows = pd.read_parquet(out / "per_segment_frame_measurements.parquet")
    rows["file_hash"] = rows.FileName.map(lambda f: hashlib.sha256(f.encode()).hexdigest())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 6, figsize=(19, 10))
    examples = []
    for group, ax in zip(ALL_SEGMENTS, axes.ravel()):
        candidates = rows[rows.segment.eq(group) & rows.target_path_pixels.ge(20)
                          & rows.dominant_component_fraction.ge(.6)].sort_values(["file_hash", "frame"])
        if candidates.empty:
            ax.set_title(group + ": no qualifying path")
            continue
        row = candidates.iloc[0]
        with np.load(row.map_file) as z:
            ix = np.flatnonzero(z["frame_idx"] == row.frame)[0]
            _, profiles = segment_measurements(z["lab"][ix], return_profiles=True)
        profile = profiles[group]
        x, width, reference, selected = profile["s"], profile["diameter"], profile["reference"], profile["target"]
        ax.plot(x, width, color="#20639b", label="Mask width")
        ax.plot(x, reference, "--", color="#777777", label="Local reference")
        ax.fill_between(x, 0, max(reference)*1.05, where=selected, color="#98df8a", alpha=.18)
        deficit = selected & (width <= .7*reference)
        ax.fill_between(x, width, reference, where=deficit, color="#ffb454", alpha=.6)
        peak = profile["peak"]
        ax.plot(x[peak], width[peak], "o", color="#e45756", markersize=4)
        ax.set_title(group, fontsize=10)
        ax.set_xlabel("Visible path distance (pixels)", fontsize=8)
        ax.set_ylabel("Mask width (pixels)", fontsize=8)
        ax.tick_params(labelsize=7)
        examples.append(dict(segment=group, filename_sha256=row.file_hash, frame=int(row.frame),
                             selection="first filename-hash/frame with >=20 path pixels and dominant fraction>=.6",
                             uses_physiology_outcomes=False))
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("All 18 segments: anatomical mask-width proxies; orange = >=30% local deficit\nNo manual QCA validation; no clinical stenosis interpretation", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(out / "all18_width_profiles.png", dpi=150)
    plt.close(fig)
    summary = rows.groupby("segment").diameter_narrowing_percent.agg(["median", "count"])
    qc = dict(profiles_displayed=len(examples), selection_uses_outcomes=False, clinical_validation=False,
              note="Substantial deficits in many masks can reflect taper, endpoints, overlap or segmentation errors; do not read these as clinical stenosis percentages.",
              segment_median_local_width_deficit_min=float(summary["median"].min()),
              segment_median_local_width_deficit_max=float(summary["median"].max()), examples=examples,
              source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out / "profile_figure_qc.json").write_text(json.dumps(qc, indent=2) + "\n")
    (out / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    if a.wandb:
        import wandb
        url = (out / "wandb_url.txt").read_text().strip()
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", id=url.rsplit("/", 1)[-1], resume="must")
        run.log({"measurements/all18_width_profiles": wandb.Image(str(out / "all18_width_profiles.png"))})
        run.summary.update({k: v for k, v in qc.items() if k != "examples"})
        run.finish()
    print(json.dumps({k: v for k, v in qc.items() if k != "examples"}, indent=2))


if __name__ == "__main__":
    main()
