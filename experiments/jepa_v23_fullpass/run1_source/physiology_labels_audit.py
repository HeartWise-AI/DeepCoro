"""Rebuild auditable continuous LAD physiology cohorts without invented timing.

Retains existing measurement selection (most distal measured LAD position per
study/modality), enforces diagnostic left-coronary contrast/no-stent videos,
drops unknown patient IDs, checks split conflicts, and saves counts/provenance.
The source supplies study-level values, so pressure pre/post-PCI timing remains
unresolved and is stated in the machine-readable audit. No report stenosis is
an experiment input.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = "/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2017-2024_VIDEO_LEVEL_with_status_and_split.parquet"
SEGMENTS = ("prox_lad", "mid_lad", "dist_lad")


def build(source, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["StudyInstanceUID", "patient_id_anon", "Split", "status", "FileName", "DICOMPath",
            "main_structure_name", "contrast_agent_class", "stent_presence_class", "StudyDate",
            "SeriesTime", "AcquisitionTime", "ContentTime", "ImagerPixelSpacing",
            "DistanceSourceToPatient", "DistanceSourceToDetector", "Rows", "Columns"]
    cols += [f"{s}_{m}" for s in SEGMENTS for m in ("FFRHYPEREMIE", "IFRHYPER", "pcidone")]
    v = pd.read_parquet(source, columns=cols)
    physcols = [f"{s}_{m}" for s in SEGMENTS for m in ("FFRHYPEREMIE", "IFRHYPER")]
    has_value = v[physcols].notna().any(axis=1)
    v = v[has_value].copy()
    conflict = v.groupby("StudyInstanceUID")[physcols].nunique().gt(1).any(axis=1)
    if conflict.any():
        raise ValueError(f"{int(conflict.sum())} studies have conflicting continuous values across video rows")
    st = v.groupby("StudyInstanceUID", sort=False).first()
    rows = []
    for uid, r in st.iterrows():
        for kind, suffix, threshold in (("FFR", "FFRHYPEREMIE", 0.80), ("iFR", "IFRHYPER", 0.89)):
            vals = {s: float(r[f"{s}_{suffix}"]) for s in SEGMENTS
                    if pd.notna(r[f"{s}_{suffix}"]) and 0 < r[f"{s}_{suffix}"] <= 1.05}
            if not vals:
                continue
            pos = [s for s in SEGMENTS if s in vals][-1]
            rows.append(dict(StudyInstanceUID=uid, patient_id_anon=r.patient_id_anon,
                             Split=r.Split, kind=kind, position=pos, value=vals[pos],
                             abnormal=int(vals[pos] <= threshold), n_positions=len(vals),
                             pci_done_lad=int(any(r[f"{s}_pcidone"] == 1 for s in SEGMENTS)),
                             pressure_timing_verified=False,
                             wire_position_verified=False,
                             pci_status_complete=all(pd.notna(r[f"{s}_pcidone"]) for s in SEGMENTS)))
    labels = pd.DataFrame(rows)
    diagnostic = v[(v.status == "diagnostic") & v.main_structure_name.eq("Left Coronary")
                   & v.contrast_agent_class.eq(1) & v.stent_presence_class.eq(0)].drop_duplicates("FileName").copy()
    nvideo = diagnostic.groupby("StudyInstanceUID").size()
    labels["n_diag_left_videos"] = labels.StudyInstanceUID.map(nvideo).fillna(0).astype(int)
    usable = labels[labels.n_diag_left_videos > 0].copy()
    known_pid = usable.patient_id_anon.notna() & usable.patient_id_anon.astype(str).str.strip().ne("")
    known_pid &= ~usable.patient_id_anon.astype(str).str.lower().isin(("nan", "none", "unknown", "null"))
    strict = usable[known_pid].copy()
    splitcounts = strict.groupby("patient_id_anon").Split.nunique()
    conflict_pids = set(splitcounts[splitcounts > 1].index)
    # A fixed test cohort takes priority. Known-ID conflicts are removed from
    # development, with the actual number recorded; unknown IDs are never guessed.
    test_pids = set(strict.loc[strict.Split.eq("test"), "patient_id_anon"])
    excluded_conflicts = strict.Split.ne("test") & strict.patient_id_anon.isin(test_pids)
    strict = strict[~excluded_conflicts].copy()
    train_patients = set(strict.loc[strict.Split.ne("test"), "patient_id_anon"])
    assert not train_patients & test_pids
    assert not set(strict.loc[strict.Split.ne("test"), "StudyInstanceUID"]) & set(strict.loc[strict.Split.eq("test"), "StudyInstanceUID"])
    diagnostic = diagnostic[diagnostic.StudyInstanceUID.isin(strict.StudyInstanceUID)]
    calibrated = diagnostic[["ImagerPixelSpacing", "DistanceSourceToPatient", "DistanceSourceToDetector"]].notna().all(axis=1)
    counts = strict.groupby(["kind", "Split", "position"]).agg(
        rows=("value", "size"), patients=("patient_id_anon", "nunique"), studies=("StudyInstanceUID", "nunique"),
        abnormal=("abnormal", "mean"), pci_same_study=("pci_done_lad", "sum")).reset_index()
    audit = {
        "source": str(source), "target_selection": "most distal reported LAD segment containing a pressure value per study and modality",
        "wire_position_verified": False,
        "position_resolution": "report segment only; no pressure-wire coordinates or pullback location",
        "pressure_timing_verified": False,
        "pressure_timing_limitation": "Study-level pressure values have no pre/post-PCI measurement timestamp. Diagnostic no-stent videos do not prove pressure timing.",
        "diagnostic_status_source": "supplied video-level status; not independently adjudicated",
        "all_label_rows": len(labels), "diagnostic_label_rows": len(usable),
        "unknown_patient_label_rows_excluded": int((~known_pid).sum()),
        "unknown_patient_rows_by_split": usable.loc[~known_pid].groupby("Split").size().to_dict(),
        "known_patient_ids_across_supplied_splits": len(conflict_pids),
        "development_test_patient_overlap_rows_excluded": int(excluded_conflicts.sum()),
        "strict_rows_by_split": strict.groupby("Split").size().to_dict(),
        "strict_patients_by_split": strict.groupby("Split").patient_id_anon.nunique().to_dict(),
        "strict_studies_by_split": strict.groupby("Split").StudyInstanceUID.nunique().to_dict(),
        "diagnostic_left_no_stent_videos": len(diagnostic),
        "videos_with_calibration_fields": int(calibrated.sum()),
        "test_development_patient_overlap": 0,
        "report_stenosis_used_as_input": False,
        "no_lad_pci_sensitivity_rows_by_split": strict.query("pci_done_lad == 0").groupby("Split").size().to_dict(),
        "no_lad_pci_sensitivity_definition": "no LAD PCI recorded in source segment flags; this does not independently establish pressure timing",
    }
    labels.to_parquet(out / "all_continuous_labels.parquet", index=False)
    strict.to_parquet(out / "strict_labels.parquet", index=False)
    diagnostic.to_parquet(out / "diagnostic_left_videos.parquet", index=False)
    counts.to_csv(out / "label_counts.csv", index=False)
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)
    return strict, diagnostic, audit


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=SOURCE)
    ap.add_argument("--out", default="physiology_geometry_v1")
    args = ap.parse_args()
    build(args.source, args.out)
