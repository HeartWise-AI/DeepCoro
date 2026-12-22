"""Outcome-independent raw diagnostic study input assembly.

Only the authoritative clinical ``status == diagnostic`` flag selects videos.
No main_structure, contrast, stent, masks, teacher scores, or pressure values are
read. Every consumer applies its recorded deterministic up-to12-view cap.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


def authoritative_diagnostic_videos(study_uids, source_path=None):
    """Return all diagnostic filenames for the requested fixed study IDs."""
    if source_path is None:
        from fit_heads import P
        source_path = P
    requested = {str(x) for x in study_uids}
    if not requested:
        raise ValueError("Raw study input assembly needs at least one requested study")
    # Deliberately do not read any VasoVision-predicted selection fields.
    source = pd.read_parquet(source_path, columns=["StudyInstanceUID", "FileName", "status"])
    mapping_counts = source.groupby("FileName").StudyInstanceUID.nunique()
    ambiguous = set(mapping_counts[mapping_counts > 1].index)
    selected = source[source.StudyInstanceUID.isin(requested)].copy()
    ambiguous_selected = selected.FileName.isin(ambiguous)
    excluded_ambiguous = selected.loc[ambiguous_selected, "FileName"].nunique()
    selected = selected[~ambiguous_selected & selected.status.eq("diagnostic")]
    selected = selected.drop_duplicates("FileName").sort_values(["StudyInstanceUID", "FileName"]).reset_index(drop=True)
    represented = set(selected.StudyInstanceUID.astype(str))
    missing = sorted(requested-represented)
    pairs = selected.StudyInstanceUID.astype(str)+"\t"+selected.FileName.astype(str)
    audit = {"input_protocol": "all_authoritative_diagnostic_videos",
             "selection_fields": ["StudyInstanceUID", "FileName", "status"],
             "predicted_view_contrast_stent_gates_used": False,
             "requested_studies": len(requested), "represented_studies": len(represented),
             "raw_diagnostic_videos": len(selected),
             "globally_ambiguous_video_paths": len(ambiguous),
             "excluded_requested_ambiguous_video_paths": int(excluded_ambiguous),
             "studies_without_verified_diagnostic_video": missing,
             "study_uid_sha256": hashlib.sha256("\n".join(sorted(requested)).encode()).hexdigest(),
             "study_video_pairs_sha256": hashlib.sha256("\n".join(pairs).encode()).hexdigest(),
             "source_path": str(Path(source_path).resolve()),
             "ordering": "filename ascending within each study; model applies its explicit max_views cap"}
    return selected, audit


def with_authoritative_diagnostic_inputs(study_rows, source_path=None, require_all=True):
    """Replace a fixed cohort's file lists, preserving its labels/HMACs/splits.

    Returns (updated_rows, audit). The fixed study IDs are never outcome-filtered
    or silently removed. A cohort member without a verified diagnostic video
    raises by default, so the caller must resolve the eligibility explicitly.
    """
    rows = study_rows.copy()
    key = "uid" if "uid" in rows else "StudyInstanceUID"
    if key not in rows or rows[key].duplicated().any():
        raise ValueError("Raw input assembly expects unique study identifiers")
    videos, audit = authoritative_diagnostic_videos(rows[key], source_path)
    if require_all and audit["studies_without_verified_diagnostic_video"]:
        raise ValueError(f"{len(audit['studies_without_verified_diagnostic_video'])} fixed-cohort studies have no unambiguous authoritative diagnostic video")
    files = videos.groupby("StudyInstanceUID").FileName.apply(list)
    rows["files"] = rows[key].map(files)
    rows.attrs = dict(study_rows.attrs)
    rows.attrs["raw_input_audit"] = audit
    return rows, audit


def with_frozen_input_bags(study_rows, manifest_path, max_views=12, expected_cohort_sha256=None):
    """Apply a completed shared bag inventory exactly; no runtime refill."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_text())
    if manifest.get("state") not in ("complete", "frozen"):
        raise ValueError("Frozen bag manifest must be complete before model input selection")
    if expected_cohort_sha256 and manifest.get("canonical_cohort_sha256") != expected_cohort_sha256:
        raise ValueError("Frozen bags and canonical identity cohort differ")
    cases = manifest.get("studies", [])
    mapping = {str(r["StudyInstanceUID"]):r["FileNames"] for r in cases}
    if len(mapping) != len(cases):
        raise ValueError("Frozen bag manifest contains duplicate study identifiers")
    rows = study_rows.copy()
    key = "uid" if "uid" in rows else "StudyInstanceUID"
    missing = set(rows[key].astype(str))-set(mapping)
    if missing:
        raise ValueError(f"{len(missing)} selected studies are absent from the frozen bags")
    for uid in rows[key].astype(str):
        files = mapping[uid]
        if not files:
            raise ValueError("A selected fixed-cohort study has an explicitly all-empty verified bag; resolve the common cohort before inference")
        if files != sorted(set(files)) or len(files) > max_views:
            raise ValueError("Frozen bag order/duplicates/view cap contradict the declared deterministic input protocol")
    rows["files"] = rows[key].astype(str).map(mapping)
    rows.attrs = dict(study_rows.attrs)
    rows.attrs["frozen_input_bags"] = {"path": str(path.resolve()),
                                      "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                      "input_protocol": manifest.get("input_protocol", manifest.get("model_protocol")),
                                      "failed_inventory_sha256": manifest.get("failed_inventory_sha256", manifest.get("readability_inventory_sha256"))}
    return rows, rows.attrs["frozen_input_bags"]
