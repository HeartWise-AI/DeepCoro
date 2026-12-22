"""Deterministic centreline features from the integrated model's own masks.

No segmentation model, pressure value, modality, source report, cached crop, or
calibration estimate is an input. Thirty-six scale-free mask properties plus
two observation counts are returned. Optional physical measurements require
explicit observed calibration and are not inputs to this physiology vector.
"""
from __future__ import annotations

import numpy as np
import torch

from measurements_centreline import FEATURES, profile

GEOMETRY_COLUMNS = tuple(f"{feature}_{summary}" for feature in FEATURES for summary in ("median", "p90")) + (
    "n_measured_videos", "n_measured_frames",
)
GEOMETRY_DIM = len(GEOMETRY_COLUMNS)
assert GEOMETRY_DIM == 38


def mask_geometry_vector(mask_logits, return_audit=False):
    """(V,T,26,H,W) logits or (V,T,H,W) class masks -> (1,38).

    The operation is deliberately nondifferentiable; the same shared model's
    image features carry the physiology gradient. The class-mask measurement
    branch adds no learned network or encoder pass. Missing profile features
    remain NaN for train-fitted imputation in PhysiologyHead; counts are zero.
    """
    device = mask_logits.device if isinstance(mask_logits, torch.Tensor) else torch.device("cpu")
    if isinstance(mask_logits, torch.Tensor):
        if mask_logits.ndim == 5:
            labels = mask_logits.detach().argmax(2).cpu().numpy()
        elif mask_logits.ndim == 4:
            labels = mask_logits.detach().cpu().numpy()
        else:
            raise ValueError("expected V,T,C,H,W logits or V,T,H,W masks")
    else:
        labels = np.asarray(mask_logits)
        if labels.ndim != 4:
            raise ValueError("numpy input must contain V,T,H,W class masks")
    vectors, measured_videos = [], set()
    attempted = 0
    for vi in range(len(labels)):
        # The classifier uses the same 3 uniformly spaced frames in every video.
        # This caps CPU overhead without selecting frames using outcomes or
        # external opacification/view-classification models.
        frame_indices = np.unique(np.linspace(0, len(labels[vi])-1, min(3, len(labels[vi])), dtype=int))
        for ti in frame_indices:
            attempted += 1
            measured = profile(labels[vi, ti].astype(np.uint8))
            if measured is None:
                continue
            f, _ = measured
            coverage = sum(f[f"{name}_fraction"] > .10 for name in ("prox", "mid", "dist"))
            if f["length_norm"] < .15 or coverage < 2:
                continue
            vectors.append([f[k] for k in FEATURES]); measured_videos.add(vi)
    if vectors:
        a = np.asarray(vectors, dtype=np.float32)
        values = np.stack((np.median(a, axis=0), np.quantile(a, .90, axis=0)), axis=1).ravel()
    else:
        values = np.full(2 * len(FEATURES), np.nan, dtype=np.float32)
    result = torch.as_tensor(np.r_[values, len(measured_videos), len(vectors)], dtype=torch.float32, device=device)[None]
    audit = dict(attempted_frames=attempted, measured_frames=len(vectors), measured_videos=len(measured_videos),
                 geometry_dim=GEOMETRY_DIM, source="integrated own argmax masks", encoder_passes_added=0,
                 physical_calibration_used=False, pressure_or_modality_input=False)
    return (result, audit) if return_audit else result
