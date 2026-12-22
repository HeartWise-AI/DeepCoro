"""Attest evaluation inputs when legacy model ancestry omits a cohort field.

The producer manifest is preserved. This receipt binds the actual completed
predictions to the frozen canonical evaluation identities and literal bags;
it does not fill in unknown ancestor-training provenance.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

import physiology_warm_control as control


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--evaluation",required=True);p.add_argument("--phase",required=True)
    p.add_argument("--protocol",required=True);p.add_argument("--canonical",required=True);p.add_argument("--out",required=True)
    a=p.parse_args();root=Path(a.evaluation);phase=Path(a.phase);protocol=control.read_protocol(a.protocol)
    terminal=json.loads((phase/"terminal.json").read_text());manifest=json.loads((root/"manifest.json").read_text())
    if (terminal["status"]!="complete" or terminal["exit_code"]!=0 or terminal["timed_out"] or terminal["signal"] is not None
            or manifest["state"]!="complete" or manifest["protocol_sha256"]!=protocol["protocol_sha256"]):
        raise ValueError("Only authentic complete warm inference may receive an evaluation-cohort attestation")
    _,cases=control.shared.read_bags(protocol["raw_bags"],protocol["raw_bags_sha256"],3322)
    if manifest["studies"]!=cases:raise ValueError("Actual ordered study bags differ")
    prediction=root/"test_predictions.parquet"
    if control.sha(prediction)!=manifest["runtime"]["predictions_sha256"]:raise ValueError("Completed predictions changed")
    frame=pd.read_parquet(prediction);control.require_pressure(frame,protocol)
    if frame.index.tolist()!=[c["StudyInstanceUID"] for c in cases]:raise ValueError("Completed study order differs")
    if control.sha(a.canonical)!=protocol["canonical_cohort_sha256"]:raise ValueError("Frozen canonical identity map changed")
    metadata=pd.read_parquet(a.canonical,columns=["StudyInstanceUID","canonical_patient_hash","identity_known","eligible_corrected_test","original_split"]).set_index("StudyInstanceUID")
    cohort=metadata.reindex(frame.index)
    if cohort.isna().any().any() or not cohort.identity_known.all() or not cohort.original_split.eq("test").all():
        raise ValueError("A fixed evaluation case lacks its original-test stable canonical identity")
    baseline_path=Path(protocol["producer_run"]).parent/"../audit_20261029/raw_test_readable_cap12/manifest.json"
    _,baseline=control.shared.read_bags(baseline_path,control.BASELINE_SHA,3321)
    mapping={c["StudyInstanceUID"]:c["FileNames"] for c in cases}
    if any(mapping.get(c["StudyInstanceUID"])!=c["FileNames"] for c in baseline):raise ValueError("Baseline literal bags differ")
    primary=cohort.reindex([c["StudyInstanceUID"] for c in baseline]).eligible_corrected_test
    if int(primary.sum())!=3194:raise ValueError("Predeclared corrected baseline-primary membership changed")
    receipt=dict(state="complete",scope="Evaluation input/canonical identity attestation; ancestor-training lineage remains separately limited",
                 producer_manifest_sha256=control.sha(root/"manifest.json"),producer_terminal_sha256=control.sha(phase/"terminal.json"),
                 predictions_sha256=manifest["runtime"]["predictions_sha256"],checkpoint_sha256=manifest["checkpoint_sha256"],
                 protocol_sha256=protocol["protocol_sha256"],actual_model_source_sha256=manifest["model_source_sha256"],
                 evaluation_canonical_cohort_sha256=control.sha(a.canonical),canonical_map_path=str(Path(a.canonical).resolve()),
                 producer_lineage_canonical_field=manifest.get("canonical_cohort_sha256"),producer_manifest_unchanged=True,
                 full_inference_studies=3322,baseline_literal_bags=3321,corrected_baseline_primary_studies=int(primary.sum()),
                 all_fixed_inference_identities_known=True,eligible_inference_studies=int(cohort.eligible_corrected_test.sum()),
                 clinical_outcomes_used_for_inclusion=False,model_or_input_changed=False,ancestry_audit_complete=False,
                 source_sha256=control.sha(__file__),target_gates_claimed=False)
    out=Path(a.out)
    if out.exists():raise FileExistsError("An attestation version is immutable")
    control.write(out,receipt);print(json.dumps(receipt,indent=2))


if __name__=="__main__":main()
