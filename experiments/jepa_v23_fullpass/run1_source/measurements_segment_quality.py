"""Flag endpoint sensitivity in exported mask-width proxies, without refitting.

This adds a separate QC inventory. It neither changes original measurements nor
changes the live38D physiology inputs, study eligibility or clinical labels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measurements", default="measurements_segment_pilot_v1")
    p.add_argument("--wandb", action="store_true")
    a = p.parse_args()
    out = Path(a.measurements)
    original = out / "per_segment_frame_measurements.parquet"
    rows = pd.read_parquet(original)
    keys = ["FileName", "frame", "path_domain"]
    # Main-domain path lengths are the sum of disjoint class spans. MidLCX is
    # an overlapping union and is explicitly excluded from the sum. Last-step
    # quantization makes the proximal distance approximate (about1pixel).
    domains = rows[~rows.segment.eq("mid_lcx")].groupby(keys).visible_segment_length_px.sum()
    q = rows.join(domains.rename("approximate_visible_path_px"), on=keys)
    q["approximate_peak_distance_from_first_px"] = (q.approximate_visible_path_px - q.visible_downstream_length_px).clip(lower=0)
    q["endpoint_margin_px"] = np.maximum(5, .05*q.approximate_visible_path_px)
    q["width_deficit_peak_near_visible_path_endpoint"] = (
        q.approximate_peak_distance_from_first_px.le(q.endpoint_margin_px)
        | q.visible_downstream_length_px.le(q.endpoint_margin_px))
    q["endpoint_qc_is_clinical_adjudication"] = False
    columns = ["StudyInstanceUID", *keys, "segment", "diameter_narrowing_percent",
               "approximate_visible_path_px", "approximate_peak_distance_from_first_px", "visible_downstream_length_px",
               "endpoint_margin_px", "width_deficit_peak_near_visible_path_endpoint", "endpoint_qc_is_clinical_adjudication"]
    q[columns].to_parquet(out / "endpoint_sensitivity_qc.parquet", index=False)
    table = q.groupby("segment").agg(profiles=("segment", "size"),
                 endpoint_peak_fraction=("width_deficit_peak_near_visible_path_endpoint", "mean"),
                 median_local_width_deficit=("diameter_narrowing_percent", "median"))
    table.to_csv(out / "endpoint_sensitivity_by_segment.csv")
    result = dict(profiles=len(q), endpoint_peak_fraction=float(q.width_deficit_peak_near_visible_path_endpoint.mean()),
                  original_measurements_changed=False, live38d_changed=False, clinical_labels_changed=False,
                  outcomes_used=False, clinical_validation=False,
                  rule="Either end of visible mask path within max(5pixels,5%pathlength); proximal distance reconstructed from disjoint segment spans, approximately1pixel quantization",
                  interpretation="Censored/tapering mask endpoints may dominate the reported local width deficit. These proxies are unsuitable as validated clinical stenosis measurements without independent reference validation.",
                  input_sha256=hashlib.sha256(original.read_bytes()).hexdigest(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out / "endpoint_sensitivity_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    if a.wandb:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import wandb
        fig, ax = plt.subplots(figsize=(12, 4))
        table.endpoint_peak_fraction.plot.bar(ax=ax)
        ax.set_ylabel("Fraction of peaks near visible path endpoints")
        ax.set_title("Mask-width proxy QC; no clinical labels changed")
        ax.set_ylim(0, 1)
        fig.tight_layout()
        fig.savefig(out / "endpoint_sensitivity.png", dpi=150)
        plt.close(fig)
        url = (out / "wandb_url.txt").read_text().strip()
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", id=url.rsplit("/", 1)[-1], resume="must")
        run.log({"measurements/endpoint_sensitivity": wandb.Image(str(out / "endpoint_sensitivity.png")),
                 "measurements/endpoint_table": wandb.Table(dataframe=table.reset_index())})
        run.summary.update({"measurements/"+k: v for k, v in result.items()})
        run.finish()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
