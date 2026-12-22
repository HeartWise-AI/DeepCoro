"""Counts/provenance audit of local DeepIFR and legacy QCA reference tables."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dates(series):
    if pd.api.types.is_numeric_dtype(series):
        valid = pd.to_numeric(series, errors="coerce")
        if valid.dropna().median() < 100000:
            return pd.to_datetime(valid, unit="D", origin="1899-12-30", errors="coerce")
        return pd.to_datetime(valid.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
    return pd.to_datetime(series, errors="coerce", format="mixed", dayfirst=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="physiology_pressure_timing_audit_v1")
    p.add_argument("--wandb", action="store_true")
    a = p.parse_args()
    out = Path(a.out)
    root = Path("/media/data1/datasets/DeepIFR")
    csvs = []
    for path in sorted((root / "data").glob("*.csv")):
        with open(path, "r", encoding="utf-8-sig") as stream:
            header = stream.readline()
        sep = "α" if header.count("α") > header.count(",") else ","
        names = pd.read_csv(path, nrows=0, sep=sep, engine="python").columns.tolist()
        stamps = [c for c in names if re.search(r"ffr|ifr|pressure|pression", c, re.I)
                  and re.search(r"time|heure|date", c, re.I)]
        scoped = [c for c in names if re.search(r"ffr|ifr|pressure|pression", c, re.I)
                  and re.search(r"(?:pre|post)[ _-]*(?:pci|stent|angioplast)|before|after", c, re.I)]
        csvs.append(dict(path=str(path), bytes=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns,
                         header_sha256=hashlib.sha256(header.encode()).hexdigest(), separator=sep, columns=len(names),
                         pressure_timestamp_fields=stamps, explicitly_scoped_prepost_pressure_fields=scoped,
                         full_table_values_audited=False))
    notebook = root / "2_GenerateDeepIFR.ipynb"
    cells = json.loads(notebook.read_text())["cells"]
    snippets = []
    for cell in cells:
        source = "".join(cell.get("source", []))
        if cell.get("cell_type") != "code" or "def process_status_chunk" not in source:
            continue
        parsed = ast.parse(source)
        for node in parsed.body:
            if isinstance(node, ast.FunctionDef) and node.name in ("process_status_chunk", "assign_ifr_procedure_status_parallel"):
                snippets.append(ast.get_source_segment(source, node))
    assert len(snippets) == 2
    evidence = out / "deepifr_status_definition_source.py"
    evidence.write_text("# Source excerpts only; not executed. No notebook outputs or patient rows.\n\n" + "\n\n".join(snippets) + "\n")
    qca = []
    for path in sorted(Path("/media/data1/ravram/QCA_Data").glob("*.xlsx")):
        preview = pd.read_excel(path, header=None, nrows=20)
        scores = preview.apply(lambda row: sum(bool(re.search(r"patient|diameter|reference|visit date|study date|segment length", str(x), re.I)) for x in row if pd.notna(x)), axis=1)
        header_row = int(scores.idxmax())
        df = pd.read_excel(path, header=header_row)
        columns = [str(c) for c in df.columns]
        patient = next((c for c in df.columns if re.fullmatch(r"patient\s*(?:id|number|no\.?)", str(c).strip(), re.I)), None)
        clock = next((c for c in df.columns if str(c).strip().lower() in ("study date", "visit date", "angiogram date", "date of angiogram")), None)
        dt = dates(df[clock]) if clock is not None else pd.Series(pd.NaT, index=df.index)
        years = dt.dt.year.dropna()
        qca.append(dict(file=path.name, file_sha256=sha(path), header_row=header_row, rows=len(df),
                        trial_patients=int(df[patient].nunique()) if patient is not None else None,
                        year_min=int(years.min()) if len(years) else None, year_max=int(years.max()) if len(years) else None,
                        years_2017_2024_rows=int(years.between(2017, 2024).sum()),
                        measurement_fields=[c for c in columns if re.search(r"diameter|reference|lesion.{0,3}length|vessel.{0,3}length|segment.{0,3}length", c, re.I)],
                        direct_study_uid_field=any("studyinstanceuid" in c.lower() for c in columns),
                        direct_dicom_filename_field=any("filename" in c.lower() or "dicom" in c.lower() for c in columns),
                        current_image_reference_link_verified=False, source_patient_rows_logged=False))
    result = dict(deepifr_csv_schema_audits=csvs, notebook_sha256=sha(notebook),
                  status_source_excerpt_sha256=sha(evidence),
                  deepifr_status_derivation="stent_presence_class==1; within study/view group cumulative prior positives after series-time/date sort",
                  deepifr_status_is_pressure_event_timing=False,
                  current_merged_status_exact_derivation_equivalence_verified=False,
                  qca_tables=qca, qca_same_image_link_available=False,
                  qca_reference_validation_performed=False, verified_pre_pci_measurements_added=0,
                  source_text_or_patient_identifiers_logged=False, existing_training_unchanged=True)
    (out / "additional_source_inventory.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    if a.wandb:
        import wandb
        url = (out / "wandb_url.txt").read_text().strip()
        run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", id=url.rsplit("/", 1)[-1], resume="must")
        run.log({"additional/qca_source_counts": wandb.Table(dataframe=pd.DataFrame(qca).drop(columns=["measurement_fields"]))})
        run.summary.update({"additional/deepifr_pressure_timestamp_fields": sum(len(r["pressure_timestamp_fields"]) for r in csvs),
                            "additional/pre_pci_verified_added": 0, "additional/qca_same_image_link_available": False})
        artifact = wandb.Artifact(out.name + "-additional-source-audit", type="audit")
        for name in ("additional_source_inventory.json", "deepifr_status_definition_source.py", Path(__file__).name):
            artifact.add_file(str(out / name))
        run.log_artifact(artifact)
        run.finish()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
