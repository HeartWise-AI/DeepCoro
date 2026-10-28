"""Step 1: study-level LAD physiology labels (continuous FFR/iFR), diagnostic videos only, with provenance."""
import numpy as np, pandas as pd

P = "/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2017-2024_VIDEO_LEVEL_with_status_and_split.parquet"
SEG = ["prox_lad", "mid_lad", "dist_lad"]
cols = ["StudyInstanceUID", "patient_id_anon", "Split", "status", "FileName", "main_structure_name", "contrast_agent_class", "StudyDate"]
cols += [f"{s}_{m}" for s in SEG for m in ["FFRHYPEREMIE", "IFRHYPER", "stenosis", "pcidone"]]
v = pd.read_parquet(P, columns=cols)
st = v.groupby("StudyInstanceUID").first()
rows = []
for uid, r in st.iterrows():
    for kind, col, thr in [("FFR", "FFRHYPEREMIE", 0.80), ("iFR", "IFRHYPER", 0.89)]:
        vals = {s: r[f"{s}_{col}"] for s in SEG if pd.notna(r[f"{s}_{col}"]) and 0 < r[f"{s}_{col}"] <= 1.05}
        if vals:
            # One physiology value per study and modality: the most distal measured LAD position
            # (a distal wire reading includes all upstream losses). Keep the position for analysis.
            pos = [s for s in SEG if s in vals][-1]
            rows.append(dict(StudyInstanceUID=uid, patient_id_anon=r.patient_id_anon, Split=r.Split, kind=kind, position=pos,
                             value=vals[pos], abnormal=int(vals[pos] <= thr), n_positions=len(vals),
                             pci_done_lad=int(any(r[f"{s}_pcidone"] == 1 for s in SEG)),
                             **{f"{s}_stenosis": r[f"{s}_stenosis"] for s in SEG}))
lab = pd.DataFrame(rows)
dv = v[(v.status == "diagnostic") & (v.main_structure_name == "Left Coronary") & (v.contrast_agent_class == 1)]
nd = dv.groupby("StudyInstanceUID").size().rename("n_diag_left_videos")
lab = lab.merge(nd, left_on="StudyInstanceUID", right_index=True, how="left").fillna({"n_diag_left_videos": 0})
lab.to_parquet("lad_physiology_labels.parquet", index=False)
ok = lab[lab.n_diag_left_videos > 0]
print("all", lab.groupby(["kind", "Split"]).size().unstack().to_string())
print("with >=1 diagnostic left-coronary video"); print(ok.groupby(["kind", "Split"]).agg(n=("abnormal", "size"), abn=("abnormal", "mean")).round(3).unstack().to_string())
print(ok.groupby(["kind", "position"]).size().to_string())
print("value >1:", (lab.value > 1).sum(), " pci on LAD in same study:", ok.pci_done_lad.mean().round(3))
print("studies with both FFR and iFR:", ok.StudyInstanceUID.duplicated().sum())
