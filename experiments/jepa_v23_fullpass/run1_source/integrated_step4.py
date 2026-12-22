"""Isolated Step4 adapter for a single integrated model's own anatomical masks.

No model, video, teacher, token cache, or clinical label is loaded here. Widths
and local deficits are mask-derived proxies, not QCA/stenosis measurements.
Physical values require an independently evidenced export-to-DICOM transform.
Arrival intervals require an explicit frame clock; nominal FPS alone is kept
as provenance and never silently promoted to a verified physical clock.

This module is preparation for a separately versioned model. Existing bundles,
the live 38D LAD adapter, training, and inference protocols do not import it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import re
from typing import Mapping, Sequence

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize
import torch

from integrated_model import ALL_SEGMENTS, SEGMENT_CLASSES

SCHEMA = "deepcoro.own_mask_step4.v1"
CLASS_MAPPING_SHA256 = hashlib.sha256(json.dumps(SEGMENT_CLASSES, sort_keys=True).encode()).hexdigest()
DOMAINS = {
    **{g: (1, 2, 3) for g in ("prox_rca", "mid_rca", "dist_rca")},
    **{g: (6, 7, 8) for g in ("prox_lad", "mid_lad", "dist_lad")},
    **{g: (13, 16) for g in ("prox_lcx", "mid_lcx", "dist_lcx")},
}
PARENTS = {"left_main": (), "D1": (6, 7), "D2": (7, 8), "om1": (13,),
           "om2": (13, 16), "bx": (5, 13), "lvp": (13, 16),
           "pda": (3, 16), "posterolateral": (3,)}
STATIC_FEATURES = (
    "minimum_mask_width_norm", "reference_at_minimum_norm", "reference_at_deficit_norm",
    "local_width_deficit_fraction", "local_deficit_extent_norm", "visible_downstream_length_norm",
    "visible_segment_length_norm", "visible_path_length_norm", "path_tortuosity",
)
GEOMETRY_COLUMNS = tuple(f"{name}_{s}" for name in STATIC_FEATURES for s in ("median", "p90")) + (
    "usable_profile_fraction", "endpoint_peak_fraction", "oriented_profile_fraction", "mapping_ambiguous",
)
TEMPORAL_COLUMNS = ("delay_lower_seconds_median", "delay_upper_seconds_median",
                    "delay_interval_width_seconds_median", "usable_video_fraction",
                    "left_censored_video_fraction", "right_censored_or_absent_video_fraction")
PHYSICAL_FIELDS = ("minimum_mask_width_mm", "reference_at_minimum_mm", "reference_at_deficit_mm",
                   "local_deficit_extent_mm", "visible_downstream_length_mm", "visible_segment_length_mm")


@dataclass(frozen=True)
class PhysicalContext:
    """Observed patient-plane spacing and verified axis-aligned export mapping.

    Affine rows map export pixel-centre (y,x,1) to DICOM pixel-centre (y,x).
    Decoder-to-export resize uses align_corners=False, as the integrated model.
    Hashes identify the evidence; shape equality is not evidence of identity.
    Rotation/shear/flip and per-frame-changing transforms are unsupported v1.
    """
    dicom_shape_yx: tuple[int, int]
    export_shape_yx: tuple[int, int]
    patient_spacing_yx_mm: tuple[float, float]
    export_to_dicom_yx: tuple[tuple[float, float, float], tuple[float, float, float]]
    calibration_source: str
    calibration_evidence_sha256: str
    transform_evidence_sha256: str
    export_filename_sha256: str
    transform_verified: bool = False
    transform_kind: str = "axis_aligned_pixel_centres"


@dataclass(frozen=True)
class MaskTemporalSupport:
    """Source-bound local temporal support of each output mask slice.

    Current decoders repeat8two-frame token slices to16frames and add frame
    detail skips. That is not independently validated one-frame resolution.
    Global encoder attention can additionally use the whole input clip; these
    windows describe the decoder's local temporal grid, not causal influence.
    """
    output_input_positions: tuple[tuple[int, ...], ...]
    mode: str
    model_source_sha256: str
    evidence_sha256: str
    independent_frame_resolution_verified: bool = False


def tubelet_temporal_support(n_frames, *, model_source_sha256, evidence_sha256, tubelet=2):
    if n_frames < 1 or tubelet < 1 or n_frames % tubelet:
        raise ValueError("Frame count must be divisible by the declared local tubelet support")
    windows = tuple(tuple(range((i//tubelet)*tubelet, (i//tubelet+1)*tubelet)) for i in range(n_frames))
    return MaskTemporalSupport(windows, "tubelet_with_per_frame_detail", model_source_sha256, evidence_sha256, False)


def _support_windows(support, provenance, inverse, n_frames, seconds):
    if support is None:
        return None, dict(status="unavailable_mask_temporal_support", independently_resolved=False)
    if isinstance(support, Mapping):
        support = MaskTemporalSupport(**support)
    valid_hash = lambda s: isinstance(s, str) and re.fullmatch(r"[0-9a-f]{64}", s) is not None
    if (not isinstance(support, MaskTemporalSupport) or not valid_hash(support.model_source_sha256)
            or not valid_hash(support.evidence_sha256) or len(support.output_input_positions) != n_frames):
        raise ValueError("Mask temporal support requires matching slices and frozen source/evidence hashes")
    windows = support.output_input_positions
    if any(not w or any(not isinstance(i, (int, np.integer)) or i < 0 or i >= n_frames for i in w) for w in windows):
        raise ValueError("Mask support references an invalid input-frame position")
    if any(i not in windows[i] for i in range(n_frames)):
        raise ValueError("A mask slice's declared support must include its corresponding input frame")
    independent = (support.mode == "independent_frame" and support.independent_frame_resolution_verified
                   and all(tuple(w) == (i,) for i, w in enumerate(windows)))
    if support.independent_frame_resolution_verified and not independent:
        raise ValueError("Independent-frame resolution contradicts the declared temporal support")
    if support.mode not in ("independent_frame", "tubelet_with_per_frame_detail", "declared_temporal_window"):
        raise ValueError("Unsupported or unknown mask temporal-resolution declaration")
    native = np.asarray(provenance["frame_indices"])
    unique = np.unique(native)
    lower, upper = [], []
    for group in range(len(unique)):
        positions = [j for i in np.flatnonzero(inverse == group) for j in windows[i]]
        lower.append(int(native[positions].min())); upper.append(int(native[positions].max()))
    lower, upper = np.asarray(lower), np.asarray(upper)
    bounds = dict(lower_native=lower, upper_native=upper, independent=independent,
                  lower_seconds=seconds[np.searchsorted(unique, lower)] if seconds is not None else None,
                  upper_seconds=seconds[np.searchsorted(unique, upper)] if seconds is not None else None)
    return bounds, dict(status="source_bound_local_support", mode=support.mode,
                        output_slices=n_frames, distinct_local_windows=len(set(tuple(w) for w in windows)),
                        maximum_support_positions=max(map(len, windows)), independently_resolved=independent,
                        per_frame_detail_does_not_grant_independence=True,
                        model_source_sha256=support.model_source_sha256, evidence_sha256=support.evidence_sha256,
                        global_encoder_context="whole clip; local support is not a causal influence bound")


def physical_context_from_observed_metadata(metadata, *, export_shape_yx, export_to_dicom_yx,
                                            calibration_evidence_sha256, transform_evidence_sha256,
                                            export_filename,
                                            transform_verified=False):
    """Parse documented DICOM fields without reading a DICOM/cache at inference.

    A caller can obtain this metadata alongside its raw clip. Detector spacing
    alone and PixelSpacing without a declared patient-plane calibration type
    are insufficient. No surrogate/default spacing is supplied on failure.
    """
    def pair(value):
        a = np.asarray(value, float)
        if a.shape != (2,) or not np.isfinite(a).all() or np.any(a <= 0):
            raise ValueError("invalid observed pixel spacing")
        return tuple(a)
    try:
        native = (int(metadata["Rows"]), int(metadata["Columns"]))
        calibration_type = str(metadata.get("PixelSpacingCalibrationType", "")).upper()
        if metadata.get("per_frame_calibration_required"):
            return None, "unsupported_per_frame_calibration"
        if calibration_type in ("GEOMETRY", "FIDUCIAL") and "PixelSpacing" in metadata:
            spacing = pair(metadata["PixelSpacing"])
            source = "observed_"+calibration_type.lower()+"_pixelspacing"
        elif all(k in metadata for k in ("ImagerPixelSpacing", "DistanceSourceToPatient", "DistanceSourceToDetector")):
            detector = np.asarray(pair(metadata["ImagerPixelSpacing"]))
            ratio = float(metadata["DistanceSourceToPatient"])/float(metadata["DistanceSourceToDetector"])
            if not np.isfinite(ratio) or not 0 < ratio < 1:
                return None, "invalid_source_patient_detector_distances"
            spacing = tuple(detector*ratio)
            source = "observed_imager_spacing_magnification_estimate"
        else:
            return None, "unavailable_patient_plane_calibration"
        context = PhysicalContext(native, tuple(export_shape_yx), spacing,
                                  tuple(tuple(float(v) for v in r) for r in export_to_dicom_yx), source,
                                  calibration_evidence_sha256, transform_evidence_sha256,
                                  hashlib.sha256(str(export_filename).encode()).hexdigest(), transform_verified)
        return context, "observed_metadata_requires_transform_validation"
    except (KeyError, ValueError, TypeError, ZeroDivisionError):
        return None, "invalid_or_missing_observed_calibration"


def physical_spacing(context: PhysicalContext | None, mask_shape, export_shape, *, export_filename=None):
    """Return (dy,dx) millimetres only when the complete supported chain exists."""
    audit = dict(status="unavailable_no_calibration", calibrated=False, clinical_validated=False,
                 decoder_shape_yx=list(mask_shape), export_shape_yx=list(export_shape))
    if context is None:
        return None, audit
    audit["evidence"] = asdict(context)
    valid_hash = lambda s: isinstance(s, str) and re.fullmatch(r"[0-9a-f]{64}", s) is not None
    if (not context.transform_verified or not valid_hash(context.transform_evidence_sha256)
            or not valid_hash(context.calibration_evidence_sha256)):
        audit["status"] = "unavailable_unverified_transform_or_evidence"
        return None, audit
    if (not isinstance(export_filename, str) or not valid_hash(context.export_filename_sha256)
            or hashlib.sha256(export_filename.encode()).hexdigest() != context.export_filename_sha256):
        audit["status"] = "unavailable_context_belongs_to_unverified_or_different_export"
        return None, audit
    if context.calibration_source not in ("observed_geometry_pixelspacing", "observed_fiducial_pixelspacing",
                                          "observed_imager_spacing_magnification_estimate"):
        audit["status"] = "unavailable_unsupported_calibration_source"
        return None, audit
    affine, spacing = np.asarray(context.export_to_dicom_yx, float), np.asarray(context.patient_spacing_yx_mm, float)
    native, export = np.asarray(context.dicom_shape_yx), np.asarray(context.export_shape_yx)
    if (tuple(export) != tuple(export_shape) or np.any(native < 1) or np.any(export < 1)
            or affine.shape != (2, 3) or spacing.shape != (2,) or not np.isfinite(affine).all()
            or not np.isfinite(spacing).all() or np.any(spacing <= 0)):
        audit["status"] = "unavailable_invalid_shapes_spacing_or_transform"
        return None, audit
    if (context.transform_kind != "axis_aligned_pixel_centres" or affine[0, 0] <= 0 or affine[1, 1] <= 0
            or abs(affine[0, 1]) > 1e-10 or abs(affine[1, 0]) > 1e-10):
        audit["status"] = "unavailable_unsupported_rotation_shear_flip_or_transform"
        return None, audit
    # Image edges, rather than rounded pixel centres, must remain in the DICOM.
    low = affine @ np.array([-.5, -.5, 1.])
    high = affine @ np.r_[export-.5, 1.]
    if np.any(low < -.5-1e-5) or np.any(high > native-.5+1e-5):
        audit["status"] = "unavailable_transform_outside_dicom_field"
        return None, audit
    step = export / np.asarray(mask_shape, float) * np.diag(affine[:, :2]) * spacing
    audit.update(status="metadata_supported_patient_plane_proxy", calibrated=True,
                 mm_per_decoder_pixel_yx=step.tolist(), foreshortening_corrected=False,
                 calibration_is_patient_plane_estimate=True)
    return tuple(step), audit


def _axis(path, spacing=(1., 1.)):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0)*np.asarray(spacing), axis=1))]


def _trace(mask, coordinate_spacing=(1., 1.)):
    """Dominant-component geodesic diameter; no screen-coordinate orientation."""
    labels, count = ndimage.label(mask, np.ones((3, 3)))
    if not count:
        return None
    sizes = np.bincount(labels.ravel()); sizes[0] = 0
    dominant = labels == sizes.argmax()
    coords = np.argwhere(skeletonize(dominant))
    if len(coords) < 6:
        return None
    node = np.full(mask.shape, -1, np.int32); node[tuple(coords.T)] = np.arange(len(coords))
    sources, targets, weights = [], [], []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        yy, xx = coords[:, 0]+dy, coords[:, 1]+dx
        inside = (yy >= 0) & (yy < mask.shape[0]) & (xx >= 0) & (xx < mask.shape[1])
        a = np.flatnonzero(inside); b = node[yy[inside], xx[inside]]; keep = b >= 0
        a, b = a[keep], b[keep]
        weight = np.linalg.norm(np.array([dy, dx])*np.asarray(coordinate_spacing))
        sources.extend((a, b)); targets.extend((b, a)); weights.extend((np.full(len(a), weight),)*2)
    graph = coo_matrix((np.concatenate(weights), (np.concatenate(sources), np.concatenate(targets))),
                       shape=(len(coords), len(coords))).tocsr()
    distance = dijkstra(graph, directed=False, indices=0)
    first = int(np.argmax(np.where(np.isfinite(distance), distance, -1)))
    distance, previous = dijkstra(graph, directed=False, indices=first, return_predecessors=True)
    last = int(np.argmax(np.where(np.isfinite(distance), distance, -1)))
    path = [last]
    while path[-1] != first:
        p = int(previous[path[-1]])
        if p < 0:
            return None
        path.append(p)
    return dict(path=coords[np.asarray(path[::-1])], dominant=dominant, component_count=int(count),
                dominant_component_fraction=float(sizes.max()/mask.sum()),
                skeleton_branch_nodes=int((np.diff(graph.indptr) > 2).sum()))


def _orient(path, lab, group, trace):
    """Class order or a unique observed parent attachment; never screen direction."""
    if trace["component_count"] != 1:
        return path, "unverified_disconnected_domain"
    if trace["skeleton_branch_nodes"] > 2:
        return path, "unverified_branch_or_overlap_topology"
    if group in DOMAINS:
        rank = {c: i for i, c in enumerate(DOMAINS[group])}
        values = np.array([rank[int(v)] for v in lab[tuple(path.T)]])
        edge = max(1, len(path)//10)
        start, stop = np.median(values[:edge]), np.median(values[-edge:])
        if start == stop:
            return path, "unverified_single_class_or_nonmonotone_path"
        if start > stop:
            path, values = path[::-1].copy(), values[::-1].copy()
        changes = np.diff(values); changes = changes[changes != 0]
        if not len(changes) or np.mean(changes > 0) < .8:
            return path, "unverified_nonmonotone_class_order"
        return path, "anatomical_class_order_proxy"
    parents = PARENTS.get(group, ())
    parent = np.isin(lab, parents)
    if not parent.any():
        return path, "unverified_missing_parent_attachment"
    # The skeleton ends inside a thick mask's rounded cap. Test actual mask
    # adjacency and project its contact region onto the path, rather than
    # assuming a skeleton endpoint must itself touch the parent label.
    contacts = trace["dominant"] & ndimage.binary_dilation(parent, np.ones((3, 3)))
    _, n = ndimage.label(contacts, np.ones((3, 3)))
    if n != 1:
        return path, "unverified_multiple_or_missing_parent_contacts"
    distance = ndimage.distance_transform_edt(~contacts)
    contact = int(np.argmin(distance[tuple(path.T)]))
    margin = max(3, int(.1*len(path)))
    if contact <= margin:
        return path, "observed_parent_attachment_proxy"
    if contact >= len(path)-1-margin:
        return path[::-1].copy(), "observed_parent_attachment_proxy"
    return path, "unverified_parent_contact_inside_path"


def _empty_geometry(group, status):
    return dict(segment=group, status=status, usable_for_head=False,
                **{name: np.nan for name in STATIC_FEATURES},
                **{name: np.nan for name in PHYSICAL_FIELDS},
                endpoint_peak=False, orientation_verified=False, mapping_ambiguous=group == "mid_lcx",
                clinical_measurement_validated=False, measurement_type="own anatomical mask width proxy")


def frame_geometry(lab, spacing_mm=None, *, export_shape=None, return_profiles=False):
    """Fixed all18 rows, with the known full-field decoder resize undone.

    Pixel widths/distances are in exported-video coordinates, approximated on
    the decoder lattice. ``spacing_mm`` must have passed ``physical_spacing``
    in a deployment caller. This low-level helper never guesses calibration.
    """
    lab = np.asarray(lab)
    if lab.ndim != 2 or not np.issubdtype(lab.dtype, np.integer) or np.any((lab < 0) | (lab > 25)):
        raise ValueError("Expected one 2D own anatomical class mask, labels0..25")
    rows, profiles, paths = [], {}, {}
    export_shape = lab.shape if export_shape is None else tuple(export_shape)
    if len(export_shape) != 2 or any(not np.isfinite(v) or v <= 0 for v in export_shape):
        raise ValueError("Exported-video shape must be two positive dimensions")
    coordinate_spacing = np.asarray(export_shape, float)/np.asarray(lab.shape, float)
    scale = float(max(export_shape))
    for group in ALL_SEGMENTS:
        classes = SEGMENT_CLASSES[group]; domain = DOMAINS.get(group, classes)
        if domain not in paths:
            paths[domain] = _trace(np.isin(lab, domain), coordinate_spacing)
        trace = paths[domain]
        row = _empty_geometry(group, "unobserved_or_insufficient_mask")
        if trace is None:
            rows.append(row); continue
        path, orientation = _orient(trace["path"], lab, group, trace)
        axis = _axis(path, coordinate_spacing)
        target = np.isin(lab[tuple(path.T)], classes)
        radius = ndimage.distance_transform_edt(trace["dominant"], sampling=coordinate_spacing)
        width = ndimage.gaussian_filter1d(ndimage.median_filter(2*radius[tuple(path.T)], size=3), .6)
        window = max(9, (len(width)//3) | 1)
        reference = np.maximum(ndimage.gaussian_filter1d(ndimage.percentile_filter(width, 80, size=window, mode="nearest"), max(1, window/8)), width)
        deficit = np.clip(1-width/np.maximum(reference, 1e-8), 0, 1)
        margin = max(5.*min(coordinate_spacing), .05*axis[-1])
        endpoint = (axis < margin) | (axis[-1]-axis < margin)
        border = (path[:, 0] <= 1) | (path[:, 0] >= lab.shape[0]-2) | (path[:, 1] <= 1) | (path[:, 1] >= lab.shape[1]-2)
        selected = target & ~endpoint & ~border
        raw_peak = int(np.argmax(np.where(target, deficit, -1)))
        row.update(endpoint_peak=bool(endpoint[raw_peak]), raw_peak_local_deficit=float(deficit[raw_peak]),
                   component_count=trace["component_count"], dominant_component_fraction=trace["dominant_component_fraction"],
                   target_path_pixels=int(target.sum()), interior_target_pixels=int(selected.sum()),
                   pixel_coordinate_basis="exported video; known full-field decoder resize",
                   decoder_to_export_spacing_yx=coordinate_spacing.tolist(),
                   downstream_orientation=orientation, orientation_verified=orientation.endswith("_proxy"),
                   overlap_or_branch_uncertainty=trace["skeleton_branch_nodes"] > 2,
                   visible_downstream_is_censored=True, downstream_scope="visible dominant path only; not full distal coronary tree",
                   segment_mapping="overlapping proximal/distal LCX union" if group == "mid_lcx" else "released anatomical class mapping",
                   multiple_branch_union=len(classes) > 1 and group not in DOMAINS)
        if selected.sum() < 4:
            row["status"] = "insufficient_interior_target_path"
            rows.append(row); continue
        peak = int(np.argmax(np.where(selected, deficit, -1)))
        minimum = int(np.argmin(np.where(selected, width, np.inf)))
        local = (deficit >= .30) & selected
        components, _ = ndimage.label(local)
        local_extent = components == components[peak] if local[peak] else np.zeros(len(path), bool)
        # Edge integration avoids adding a fictitious last pixel to every span.
        def length(mask, s):
            return float(np.sum(np.diff(s)*(mask[:-1] & mask[1:])))
        oriented = row["orientation_verified"]
        row.update(status="interior_mask_proxy", usable_for_head=trace["dominant_component_fraction"] >= .6 and group != "mid_lcx",
                   minimum_mask_width_px=float(width[minimum]), reference_at_minimum_px=float(reference[minimum]),
                   reference_at_deficit_px=float(reference[peak]), local_deficit_extent_px=length(local_extent, axis),
                   minimum_mask_width_norm=float(width[minimum]/scale), reference_at_minimum_norm=float(reference[minimum]/scale),
                   reference_at_deficit_norm=float(reference[peak]/scale), local_width_deficit_fraction=float(deficit[peak]),
                   local_deficit_extent_norm=length(local_extent, axis)/scale,
                   visible_downstream_length_norm=float((axis[-1]-axis[peak])/scale) if oriented else np.nan,
                   visible_segment_length_norm=length(target, axis)/scale, visible_path_length_norm=float(axis[-1]/scale),
                   path_tortuosity=float(axis[-1]/max(np.linalg.norm((path[-1]-path[0])*coordinate_spacing), 1e-8)),
                   selected_peak_index=peak, minimum_index=minimum, endpoint_margin_px=margin)
        if spacing_mm is not None:
            physical_axis = _axis(path, spacing_mm)
            physical_radius = ndimage.distance_transform_edt(trace["dominant"], sampling=spacing_mm)
            dw = ndimage.gaussian_filter1d(ndimage.median_filter(2*physical_radius[tuple(path.T)], size=3), .6)
            dr = np.maximum(ndimage.gaussian_filter1d(ndimage.percentile_filter(dw, 80, size=window, mode="nearest"), max(1, window/8)), dw)
            physical_deficit = np.clip(1-dw/np.maximum(dr, 1e-8), 0, 1)
            physical_peak = int(np.argmax(np.where(selected, physical_deficit, -1)))
            physical_minimum = int(np.argmin(np.where(selected, dw, np.inf)))
            physical_local = (physical_deficit >= .30) & selected
            physical_components, _ = ndimage.label(physical_local)
            physical_extent = physical_components == physical_components[physical_peak] if physical_local[physical_peak] else np.zeros(len(path), bool)
            row.update(minimum_mask_width_mm=float(dw[physical_minimum]), reference_at_minimum_mm=float(dr[physical_minimum]),
                       reference_at_deficit_mm=float(dr[physical_peak]), local_deficit_extent_mm=length(physical_extent, physical_axis),
                       visible_downstream_length_mm=float(physical_axis[-1]-physical_axis[physical_peak]) if oriented else np.nan,
                       visible_segment_length_mm=length(target, physical_axis),
                       physical_minimum_index=physical_minimum, physical_peak_index=physical_peak)
        rows.append(row)
        if return_profiles:
            profiles[group] = dict(path=path, distance_px=axis, mask_width_px=width, reference_width_px=reference,
                                   target=target, interior_target=selected, local_deficit=local_extent, peak=peak,
                                   raw_peak=raw_peak, minimum=minimum)
    return (rows, profiles) if return_profiles else rows


def _clock(provenance, n_frames):
    """Resolve distinct selected frames; reject contradictory repeated clocks."""
    raw = provenance.get("frame_indices")
    if raw is None:
        return None, None, None, dict(status="unavailable_frame_indices", verified=False)
    indices = np.asarray(raw)
    if (indices.shape != (n_frames,) or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(np.diff(indices) < 0)):
        raise ValueError("Frame provenance must contain ordered nonnegative native integer indices")
    unique, inverse = np.unique(indices, return_inverse=True)
    times = provenance.get("frame_timestamps_seconds")
    source = provenance.get("frame_clock_source")
    verified = provenance.get("frame_clock_verified") is True
    basis = "unavailable_nominal_fps_only" if provenance.get("native_fps") else "unavailable_frame_clock"
    selected_times = None
    if times is not None:
        ts = np.asarray(times, float)
        if ts.shape != indices.shape or not np.isfinite(ts).all() or np.any(np.diff(ts) < 0):
            raise ValueError("Selected frame timestamps must be finite, ordered, and match mask frames")
        if any(np.ptp(ts[inverse == i]) > 1e-8 for i in range(len(unique))):
            raise ValueError("Repeated native frame indices carry inconsistent timestamps")
        supported = source == "observed_encoded_pts" or (source in ("verified_dicom_frame_time", "verified_dicom_frame_time_vector")
                    and provenance.get("dicom_frame_mapping_verified") is True)
        if verified and supported:
            selected_times = np.array([ts[inverse == i][0] for i in range(len(unique))]); basis = source
    elif verified and source == "verified_constant_encoded_fps":
        fps = provenance.get("native_fps")
        if fps is not None and np.isfinite(fps) and fps > 0:
            selected_times = unique / float(fps); basis = source
    if selected_times is not None and len(selected_times) > 1 and np.any(np.diff(selected_times) <= 0):
        raise ValueError("Distinct native frames must have strictly increasing verified timestamps")
    return unique, inverse, selected_times, dict(status=basis, verified=selected_times is not None,
                 repeated_selected_frames=int(n_frames-len(unique)), unique_selected_frames=len(unique),
                 encoded_nominal_fps=provenance.get("native_fps"), declared_clock_source=source,
                 physical_dicom_frame_mapping_verified=selected_times is not None and source is not None and source.startswith("verified_dicom"))


def _onset(area, indices, seconds, minimum_peak, support):
    row = dict(status="right_censored_or_unobserved", left_censored=False, right_censored=True,
               lower_native_frame=np.nan, upper_native_frame=np.nan, lower_seconds=np.nan,
               upper_seconds=np.nan, point_seconds=np.nan, crossing_native_frame_gap=np.nan)
    if not len(area) or max(area) < minimum_peak:
        # Absence can mean no visible vessel, segmentation failure, or a late
        # arrival. It cannot establish anatomical absence or delayed flow.
        return row
    hit = int(np.argmax(area >= .3*max(area)))
    if hit == 0:
        row.update(status="left_censored", left_censored=True, right_censored=False,
                   upper_native_frame=int(support["upper_native"][0]) if support is not None else np.nan,
                   upper_seconds=float(support["upper_seconds"][0]) if support is not None and seconds is not None else np.nan)
        return row
    gap = int(indices[hit]-indices[hit-1])
    row.update(status="interval_observed", right_censored=False, crossing_native_frame_gap=gap)
    if support is not None:
        row.update(lower_native_frame=int(support["lower_native"][hit-1]), upper_native_frame=int(support["upper_native"][hit]))
        if seconds is not None:
            row.update(lower_seconds=float(support["lower_seconds"][hit-1]), upper_seconds=float(support["upper_seconds"][hit]),
                       point_seconds=float(seconds[hit]) if support["independent"] and gap == 1 and len(indices) >= 4 else np.nan)
    return row


def temporal_measurements(labels, provenance, temporal_support=None):
    """Own-mask area-onset intervals, with clock, sampling and visibility QC."""
    labels = np.asarray(labels)
    if labels.ndim != 3 or not np.issubdtype(labels.dtype, np.integer) or np.any((labels < 0) | (labels > 25)) or not len(labels):
        raise ValueError("Temporal input must be T,H,W own anatomical labels0..25")
    indices, inverse, seconds, clock = _clock(provenance, len(labels))
    support, support_audit = (_support_windows(temporal_support, provenance, inverse, len(labels), seconds)
                              if indices is not None else (None, dict(status="unavailable_frame_indices", independently_resolved=False)))
    counts = np.array([np.bincount(m.ravel(), minlength=26) for m in labels], float)
    if indices is not None:
        counts = np.stack([np.median(counts[inverse == i], axis=0) for i in range(len(indices))])
    rows = []
    for group in ALL_SEGMENTS:
        row = dict(segment=group, status="unavailable_frame_indices", clock=clock, mask_temporal_support=support_audit,
                   method="30% of own peak anatomical area; visibility proxy", visibility_uncertain=True,
                   delay_seconds=np.nan, delay_lower_seconds=np.nan, delay_upper_seconds=np.nan,
                   left_censored=False, right_censored=True, usable_for_head=False,
                   temporal_sampling_sufficient=False, timi_validated=False)
        if indices is None:
            rows.append(row); continue
        classes = SEGMENT_CLASSES[group]
        if group == "pda":
            # Right and left PDA are distinct territories. Do not choose a
            # common clock origin if both have substantial visible masks.
            right, left = counts[:, 4].max(), counts[:, 19].max()
            reference = (1,) if right >= left else (5, 13)
            ambiguous = min(right, left) > max(8, .1*max(right, left))
        else:
            reference = (1,) if group in ("prox_rca", "mid_rca", "dist_rca", "posterolateral") else (5, 13) if group in ("prox_lcx", "mid_lcx", "dist_lcx", "om1", "om2", "lvp") else (5, 6)
            ambiguous = group == "mid_lcx"
        target = _onset(counts[:, classes].sum(1), indices, seconds, max(8, .0002*labels.shape[-2]*labels.shape[-1]), support)
        proximal = _onset(counts[:, reference].sum(1), indices, seconds, max(8, .0002*labels.shape[-2]*labels.shape[-1]), support)
        left_censored = target["left_censored"] or proximal["left_censored"]
        right_censored = target["right_censored"] or proximal["right_censored"]
        sufficient = len(indices) >= 4
        row.update(status="insufficient_temporal_samples" if not sufficient else "censored_or_unobserved_visibility" if left_censored or right_censored else "observed_visibility_interval",
                   target_onset=target, proximal_onset=proximal, reference_classes=list(reference),
                   left_censored=left_censored, right_censored=right_censored,
                   temporal_sampling_sufficient=sufficient, temporal_unique_frames=len(indices),
                   territory_or_mapping_ambiguous=ambiguous)
        observed = target["status"] == proximal["status"] == "interval_observed"
        if sufficient and observed and support is None:
            row["status"] = "unavailable_mask_temporal_support"
        elif sufficient and observed and seconds is None:
            row["status"] = "unavailable_verified_frame_clock"
        if sufficient and observed and seconds is not None and support is not None:
            row.update(delay_lower_seconds=target["lower_seconds"]-proximal["upper_seconds"],
                       delay_upper_seconds=target["upper_seconds"]-proximal["lower_seconds"],
                       usable_for_head=not ambiguous)
            if np.isfinite(target["point_seconds"]) and np.isfinite(proximal["point_seconds"]):
                row["delay_seconds"] = target["point_seconds"]-proximal["point_seconds"]
            row["reversed_arrival_interval"] = row["delay_upper_seconds"] < 0
            if row["reversed_arrival_interval"]:
                row["usable_for_head"] = False
        rows.append(row)
    return rows


def _labels(mask_logits):
    device = mask_logits.device if isinstance(mask_logits, torch.Tensor) else torch.device("cpu")
    if isinstance(mask_logits, torch.Tensor):
        if mask_logits.ndim == 5:
            if mask_logits.shape[2] != 26 or not torch.isfinite(mask_logits).all():
                raise ValueError("Own anatomical logits must have26 finite channels")
            labels = mask_logits.detach().argmax(2).cpu().numpy()
        elif mask_logits.ndim == 4:
            labels = mask_logits.detach().cpu().numpy()
        else:
            raise ValueError("Expected V,T,26,H,W logits or V,T,H,W integer labels")
    else:
        labels = np.asarray(mask_logits)
    if labels.ndim != 4 or not np.issubdtype(labels.dtype, np.integer) or np.any((labels < 0) | (labels > 25)) or min(labels.shape) < 1:
        raise ValueError("Expected nonempty V,T,H,W anatomical integer labels0..25")
    return labels, device


def extract_step4(mask_logits, video_provenance: Sequence[Mapping], physical_contexts=None, *, temporal_support=None,
                  geometry_frame_positions=None):
    """All18 head tensors, availability masks and detailed nonclinical audit.

    Nondifferentiable CPU geometry intentionally detaches only the measurements;
    callers retain their existing image-feature gradients. No absent value is
    imputed here. Future train-only normalizers must consume availability masks.
    Physical outputs remain audit-only and are excluded from these head tensors.
    """
    labels, device = _labels(mask_logits)
    geometry_positions = np.arange(labels.shape[1]) if geometry_frame_positions is None else np.asarray(geometry_frame_positions)
    if (geometry_positions.ndim != 1 or not len(geometry_positions) or not np.issubdtype(geometry_positions.dtype, np.integer)
            or np.any(geometry_positions < 0) or np.any(geometry_positions >= labels.shape[1])
            or np.any(np.diff(geometry_positions) <= 0)):
        raise ValueError("Geometry frame positions must be explicit sorted unique input positions")
    if len(video_provenance) != len(labels):
        raise ValueError("Each full-view mask video needs its exact frame provenance")
    contexts = [None]*len(labels) if physical_contexts is None else physical_contexts
    if len(contexts) != len(labels):
        raise ValueError("Physical contexts must match full-view videos exactly")
    geometry, temporal, calibration = [], [], []
    supports = temporal_support if isinstance(temporal_support, list) else [temporal_support]*len(labels)
    if len(supports) != len(labels):
        raise ValueError("Temporal-support declarations must match full-view videos")
    for vi, (clip, provenance, context, declared_support) in enumerate(zip(labels, video_provenance, contexts, supports, strict=True)):
        export = (provenance.get("native_height"), provenance.get("native_width"))
        export_observed = all(isinstance(v, (int, np.integer)) and v > 0 for v in export)
        if not export_observed:
            if context is not None:
                raise ValueError("Physical mapping requires observed exported video dimensions")
            export = clip.shape[-2:]
        spacing, audit = physical_spacing(context, clip.shape[-2:], export, export_filename=provenance.get("FileName"))
        audit["export_dimensions_observed"] = export_observed
        calibration.append(dict(video_index=vi, **audit))
        # Repeated short-clip selections are not independent native frames.
        # Keep the first corresponding prediction for geometry; the temporal
        # adapter conservatively combines all declared support windows.
        selected = geometry_positions
        if provenance.get("frame_indices") is not None:
            _clock(provenance, len(clip))  # Validate before any geometry record.
            selected = geometry_positions[np.unique(np.asarray(provenance["frame_indices"])[geometry_positions], return_index=True)[1]]
        for ti in selected:
            frame = clip[ti]
            for row in frame_geometry(frame, spacing, export_shape=export):
                if not export_observed:
                    row["pixel_coordinate_basis"] = "decoder grid; exported-video dimensions unavailable"
                geometry.append(dict(video_index=vi, sampled_frame_position=int(ti),
                                     native_frame_index=int(provenance["frame_indices"][ti]) if provenance.get("frame_indices") is not None else None,
                                     **row))
        temporal.extend(dict(video_index=vi, **r) for r in temporal_measurements(clip, provenance, declared_support))
    values = np.full((18, len(GEOMETRY_COLUMNS)), np.nan, np.float32)
    temporal_values = np.full((18, len(TEMPORAL_COLUMNS)), np.nan, np.float32)
    for gi, group in enumerate(ALL_SEGMENTS):
        rows = [r for r in geometry if r["segment"] == group]
        good = [r for r in rows if r["usable_for_head"]]
        for fi, name in enumerate(STATIC_FEATURES):
            a = [r[name] for r in good if np.isfinite(r[name])]
            if a:
                values[gi, 2*fi:2*fi+2] = np.quantile(a, [.5, .9])
        values[gi, -4:] = (len(good)/len(rows), np.mean([r["endpoint_peak"] for r in rows]),
                           np.mean([r["orientation_verified"] for r in rows]), group == "mid_lcx")
        tr = [r for r in temporal if r["segment"] == group]
        usable = [r for r in tr if r["usable_for_head"]]
        if usable:
            temporal_values[gi, :3] = np.median([[r["delay_lower_seconds"], r["delay_upper_seconds"],
                           r["delay_upper_seconds"]-r["delay_lower_seconds"]] for r in usable], axis=0)
        temporal_values[gi, -3:] = (len(usable)/len(tr), np.mean([r["left_censored"] for r in tr]), np.mean([r["right_censored"] for r in tr]))
    geometry_tensor = torch.as_tensor(values, device=device)[None]
    temporal_tensor = torch.as_tensor(temporal_values, device=device)[None]
    return dict(schema=SCHEMA, groups=ALL_SEGMENTS, geometry=geometry_tensor,
                geometry_available=torch.isfinite(geometry_tensor), geometry_columns=GEOMETRY_COLUMNS,
                temporal=temporal_tensor, temporal_available=torch.isfinite(temporal_tensor), temporal_columns=TEMPORAL_COLUMNS,
                frame_geometry=geometry, video_temporal=temporal, calibration=calibration,
                audit=dict(source="current same-model own anatomical mask_logits", class_mapping_sha256=CLASS_MAPPING_SHA256,
                           encoder_calls_added=0, external_model_or_cache_calls=0,
                           physical_values_in_head_tensor=False, missing_values_imputed=False,
                           geometry_frame_positions=geometry_positions.tolist(), temporal_frame_positions="all unique native selected frames",
                           clinical_qca_validated=False, timi_validated=False, step4_certified=False,
                           timing="verified native/encoded clocks AND source-bound mask temporal support; widened intervals across sparse observations",
                           visibility="mask absence does not distinguish missing vessel, no contrast, or segmentation failure"))


def step4_from_study_output(result, video_provenance, physical_contexts=None, *, geometry_frame_positions=None):
    """Attach future head inputs after a measured same-model study forward.

    The existing result, image feature graph, and all task predictions are left
    intact. The future caller must explicitly opt in; no current model uses it.
    """
    measured = result.get("measured_encoder_calls")
    if measured not in (1, 2) or measured != result.get("encoder_passes"):
        raise ValueError("A measured1or2-call same-model result is required")
    support = result.get("mask_temporal_support")
    if support is not None:
        for declaration in support if isinstance(support, list) else [support]:
            declared_source = (declaration.get("model_source_sha256") if isinstance(declaration, Mapping)
                               else declaration.model_source_sha256)
            if not result.get("model_source_sha256") or result["model_source_sha256"] != declared_source:
                raise ValueError("Mask temporal support does not match the actual frozen study-model source")
    return extract_step4(result["mask_logits"], video_provenance, physical_contexts,
                         temporal_support=support, geometry_frame_positions=geometry_frame_positions)
