"""Audit explicit pressure pre/post-PCI evidence without exposing report text.

Regex matches are review candidates, never adjudicated timing labels. Neither
video status, no-PCI flags, nor minimum pressure values establish pre-PCI timing.
The audit does not change a training cohort and does not evaluate a model.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SOURCE = Path("/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2017-2024_VIDEO_LEVEL_with_status_and_split.parquet")
TEXT_FIELDS = ("Indications", "Recommendation", "Conclusion")
TIME_FIELDS = ("HEUREDEBUT", "HEUREFIN", "StudyTime", "series_time", "SeriesTime", "AcquisitionTime", "ContentTime", "AcquisitionDateTime")
PRESSURE = re.compile(r"\b(?:ffr|ifr|iwfr|rfr|dpr|dfr)\b|guide[ -]?pression|fractional flow")
PRE = re.compile(r"\bpre[ -]?(?:pci|dilat\w*|stent\w*|angioplast\w*|intervention\w*)\b|\bavant\b.{0,35}\b(?:dilat\w*|stent\w*|angioplast\w*|pci|intervention\w*)\b")
POST = re.compile(r"\bpost[ -]?(?:pci|dilat\w*|stent\w*|angioplast\w*|intervention\w*)\b|\bapres\b.{0,35}\b(?:dilat\w*|stent\w*|angioplast\w*|pci|intervention\w*)\b")
LAD = re.compile(r"\b(?:iva|lad|interventriculaire anterieure)\b")
OTHER_VESSEL = re.compile(r"\b(?:rca|cd|cx|lcx|circonflexe|coronaire droite)\b")
NUM = re.compile(r"(?<!\d)(?:0[.,]\d{1,3}|1[.,]0{1,3})(?!\d)")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalized(value):
    return "".join(c for c in unicodedata.normalize("NFKD", str(value).lower()) if not unicodedata.combining(c))


def contexts(text, kind=None):
    """Return narrow same-clause pressure contexts; never return raw text in output."""
    clauses = re.split(r"[\r\n;!?]+|(?<!\d)\.(?!\d)", normalized(text))
    endpoint = re.compile(r"\bffr\b" if kind == "FFR" else r"\b(?:ifr|iwfr)\b") if kind else PRESSURE
    found = []
    for clause in clauses:
        for match in endpoint.finditer(clause):
            found.append(clause[max(0, match.start()-100):min(len(clause), match.end()+100)])
    return found


def summarize_text(df):
    rows = []
    for field in TEXT_FIELDS:
        s = df[field].fillna("").astype(str).map(normalized)
        pressure = s.map(lambda x: bool(PRESSURE.search(x)))
        pre = s.map(lambda x: bool(PRE.search(x)))
        post = s.map(lambda x: bool(POST.search(x)))
        local = s.map(contexts)
        rows.append(dict(field=field, studies=len(s), nonempty=int(s.str.strip().ne("").sum()),
                         pressure_mentions=int(pressure.sum()), explicit_pre_pci_mentions=int(pre.sum()),
                         explicit_post_pci_mentions=int(post.sum()),
                         pressure_and_pre_anywhere=int((pressure & pre).sum()),
                         pressure_and_post_anywhere=int((pressure & post).sum()),
                         pressure_local_pre_candidates=int(local.map(lambda q: any(PRE.search(c) for c in q)).sum()),
                         pressure_local_post_candidates=int(local.map(lambda q: any(POST.search(c) for c in q)).sum())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=SOURCE)
    ap.add_argument("--cohort", type=Path, default=Path("physiology_canonical_geometry_v1"))
    ap.add_argument("--out", type=Path, default=Path("physiology_pressure_timing_audit_v1"))
    ap.add_argument("--wandb", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    names = pq.read_schema(a.source).names
    times = [c for c in TIME_FIELDS if c in names]
    pressure_time = [c for c in names if re.search(r"ffr|ifr|pressure|pression", c, re.I) and re.search(r"time|heure|date|prepci|postpci", c, re.I)]
    df = pd.read_parquet(a.source, columns=["StudyInstanceUID", *TEXT_FIELDS, *times])
    # Reports must be constant across video rows to attach to a study.
    conflicts = df.groupby("StudyInstanceUID")[list(TEXT_FIELDS)].nunique(dropna=True).gt(1).any(axis=1)
    reports = df.drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID")
    global_counts = summarize_text(reports)
    global_counts.to_csv(a.out / "all_source_report_counts.csv", index=False)
    labels = pd.read_parquet(a.cohort / "strict_labels.parquet")
    rows = []
    for _, label in labels.iterrows():
        r = reports.loc[label.StudyInstanceUID]
        candidates = []
        for field in TEXT_FIELDS:
            value = r[field]
            if pd.isna(value):
                continue
            for context in contexts(value, label.kind):
                vals = [float(m.group().replace(",", ".")) for m in NUM.finditer(context)]
                candidates.append(dict(field=field, pre=bool(PRE.search(context)), post=bool(POST.search(context)),
                                       lad=bool(LAD.search(context)), other_vessel=bool(OTHER_VESSEL.search(context)),
                                       value_match=any(abs(x-float(label.value)) < 0.0006 for x in vals),
                                       has_numeric_pressure=bool(vals), n_pressure_values=len(vals)))
        pre = [q for q in candidates if q["pre"]]
        post = [q for q in candidates if q["post"]]
        matched_pre = [q for q in pre if q["lad"] and not q["other_vessel"] and q["value_match"]]
        matched_post = [q for q in post if q["lad"] and not q["other_vessel"] and q["value_match"]]
        rows.append(dict(StudyInstanceUID=label.StudyInstanceUID, patient_id_anon=label.patient_id_anon,
                         Split=label.Split, kind=label.kind, position=label.position,
                         report_conflict=bool(conflicts.get(label.StudyInstanceUID, False)),
                         endpoint_mentioned=bool(candidates), local_pre_candidate=bool(pre), local_post_candidate=bool(post),
                         same_value_lad_pre_candidate=bool(matched_pre), same_value_lad_post_candidate=bool(matched_post),
                         both_pre_and_post_candidates=bool(pre and post),
                         candidate_fields=",".join(sorted({q["field"] for q in pre+post})),
                         timing_verified=False, clinical_adjudication_required=True))
    table = pd.DataFrame(rows)
    table.to_parquet(a.out / "measurement_timing_candidates.parquet", index=False)
    counts = table.groupby(["Split", "kind"]).agg(
        measurements=("kind", "size"), patients=("patient_id_anon", "nunique"),
        endpoint_mentioned=("endpoint_mentioned", "sum"), local_pre_candidates=("local_pre_candidate", "sum"),
        local_post_candidates=("local_post_candidate", "sum"),
        same_value_lad_pre_candidates=("same_value_lad_pre_candidate", "sum"),
        same_value_lad_post_candidates=("same_value_lad_post_candidate", "sum"),
        both_pre_post=("both_pre_and_post_candidates", "sum"), timing_verified=("timing_verified", "sum")).reset_index()
    counts.to_csv(a.out / "canonical_pressure_timing_counts.csv", index=False)
    coverage = {field: int(reports[field].fillna("").astype(str).str.strip().ne("").sum()) for field in times}
    audit = dict(created_utc=datetime.now(timezone.utc).isoformat(), source=str(a.source.resolve()),
                 source_bytes=a.source.stat().st_size, source_mtime_ns=a.source.stat().st_mtime_ns,
                 source_schema_sha256=hashlib.sha256("\n".join(names).encode()).hexdigest(),
                 strict_labels_sha256=digest(a.cohort / "strict_labels.parquet"),
                 audit_source_sha256=digest(__file__), reports_audited=len(reports),
                 report_text_fields=list(TEXT_FIELDS), report_conflicting_studies=int(conflicts.sum()),
                 pressure_specific_timestamp_columns=pressure_time, generic_time_field_coverage=coverage,
                 generic_timestamps_linked_to_pressure_events=False, canonical_measurements=len(table),
                 timing_verified_measurements=0, verified_pre_pci_cohort_rebuilt=False,
                 regex_candidates_only=True, candidates_require_source_review_and_clinical_adjudication=True,
                 existing_training_protocol_modified=False, report_text_logged_or_uploaded=False,
                 inference_from_diagnostic_video_status=False, inference_from_no_pci_flags=False,
                 minimum_pressure_used_as_timing_proxy=False,
                 missing_evidence="No pressure-specific event timestamp or adjudicated pre/post-PCI label is supplied; narrow report phrases are only review candidates.",
                 separate_pci_pre_post_csvs="Prediction/video-status comparison tables have no pressure endpoint or pressure-event time columns; they cannot establish pressure timing.",
                 rules={"context": "same clause and at most100 characters on either side of exact endpoint token",
                        "same_value_lad_candidate": "explicit pre/post-PCI marker, LAD/IVA token, no other-vessel token and matching recorded number in that context; still not adjudicated"})
    (a.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    Path(a.out / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    # Log counts only. The per-study review inventory and source report strings
    # deliberately remain outside W&B artifacts.
    if a.wandb:
        import wandb
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        q = counts.groupby("Split")[["measurements", "local_pre_candidates", "local_post_candidates", "same_value_lad_pre_candidates", "same_value_lad_post_candidates"]].sum()
        q.plot.bar(ax=ax)
        ax.set_ylabel("Pressure measurement rows")
        ax.set_title("Timing text candidates require adjudication; verified = 0")
        fig.tight_layout()
        fig.savefig(a.out / "timing_candidate_counts.png", dpi=150)
        plt.close(fig)
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step5-physiology",
                         name=a.out.name, job_type="pressure-timing-audit", config=audit)
        (a.out / "wandb_url.txt").write_text(run.url + "\n")
        run.log({"timing/counts": wandb.Table(dataframe=counts),
                 "timing/field_counts": wandb.Table(dataframe=global_counts),
                 "timing/count_plot": wandb.Image(str(a.out / "timing_candidate_counts.png"))})
        run.summary.update({"timing_verified_measurements": 0, "verified_pre_pci_cohort_rebuilt": False,
                            "canonical_measurements": len(table), "report_text_logged": False})
        run.finish()
    print(json.dumps({"audit": audit, "counts": counts.to_dict(orient="records")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
