"""Sample the 1,000-study Step 2 pilot: diagnostic train-split studies, distal-enriched, plus FFR/iFR studies."""
import sys
import numpy as np, pandas as pd

P = "/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2017-2024_VIDEO_LEVEL_with_status_and_split.parquet"
N, SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 1000, 0
DIST = ["dist_lad_stenosis", "dist_lcx_stenosis", "dist_rca_stenosis"]
PHYS = [f"{s}_{m}" for s in ["prox_lad", "mid_lad", "dist_lad"] for m in ["FFRHYPEREMIE", "IFRHYPER"]]
cols = ["StudyInstanceUID", "patient_id_anon", "FileName", "DICOMPath", "Split", "status", "main_structure_name",
        "contrast_agent_class", "view_class", "primary_angle", "secondary_angle"] + DIST + PHYS
v = pd.read_parquet(P, columns=cols)
v = v[(v.Split == "train") & (v.status == "diagnostic") & v.main_structure_name.isin(["Left Coronary", "Right Coronary"])
      & (v.contrast_agent_class == 1) & v.FileName.str.len().gt(0)]
st = v.groupby("StudyInstanceUID").agg(n_videos=("FileName", "size"), n_left=("main_structure_name", lambda s: (s == "Left Coronary").sum()),
                                       **{c: (c, "first") for c in DIST + PHYS})
st = st[(st.n_left >= 2) & (st.n_videos - st.n_left >= 1)]
phys_ok = lambda x: x.gt(0) & x.le(1.05)
st["has_lad_phys"] = np.any([phys_ok(st[c]) for c in PHYS], axis=0)
st["distal_disease"] = (st[DIST] >= 50).any(axis=1)
rng = np.random.default_rng(SEED)
take = lambda idx, k: list(rng.choice(idx, min(k, len(idx)), replace=False))
phys = take(st.index[st.has_lad_phys], 200)
rest = st.index.difference(phys)
enr = take(rest[st.loc[rest, "distal_disease"]], N // 2 - len(phys) // 2)
rnd = take(rest.difference(enr), N - len(phys) - len(enr))
sel = pd.concat([st.loc[phys].assign(stratum="lad_physiology"), st.loc[enr].assign(stratum="distal_enriched"),
                 st.loc[rnd].assign(stratum="random")])
print(sel.stratum.value_counts().to_dict(), "videos", int(sel.n_videos.sum()), "distal>=50 frac", sel.distal_disease.mean().round(3))
vids = v[v.StudyInstanceUID.isin(sel.index)].merge(sel[["stratum"]], left_on="StudyInstanceUID", right_index=True)
vids.to_parquet("pilot_videos.parquet"); sel.to_parquet("pilot_studies.parquet")
