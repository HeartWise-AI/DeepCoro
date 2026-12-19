"""[v3 copy, 2026-12-19 prereg_v24 stage A: frames of mhi_keyframes_nb3/v3, output v3/mhi_side_dominance.csv; device argv[1]]
Coronary side (left/right) + projection for the MHI key frames with the pvc2 view classifier (DeepCORO-JEPA v19.2, joint
video+still heads fin_joint_s0/s1, still path: grey frame repeated 16x, as arcade_view.py). Robert 2026-12-14: "rerun these as
copied frames to the view classifier/coronary classifier". Side head: 1,300/1,300 correct on ARCADE (arcade_view_report.json).
Dominance per study from cohorts/curated_v17 train_studies.dominance_target (1 = left dominant), via the private mapping (local).
Output (no identifiers): /media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v2/mhi_side_dominance.csv"""
import sys, numpy as np, pandas as pd, torch
from PIL import Image
RUN = "/media/data1/datasets/DeepCoro/procedure_classifier_retrain_20261209/train_v0/runs/20261212-1300-pvc2_jepa_v2"
sys.path.insert(0, f"{RUN}/code/view"); import view_common as V; import pvc2_common as C
V1 = "/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3"; OUT = "/volume/DeepCoro/experiments/nb3_arcade_pilot/blind_read/work/side_cand.csv"
ids = open("/volume/DeepCoro/experiments/nb3_arcade_pilot/blind_read/work/cand_ids.txt").read().split()
@torch.no_grad()
def enc_still(enc, frames):
    x = torch.stack([C.to_clip(np.repeat(f[None], C.N_FRAMES, 0)) for f in frames]).half().cuda().float()
    with torch.autocast("cuda", dtype=torch.float16): tok = enc(C.normalize(x))
    return C.reduce_tokens(tok.float(), still=True).half().cpu().numpy()
enc = C.load_encoder("cuda"); toks = []
for i in range(0, len(ids), 16):
    toks.append(enc_still(enc, [np.array(Image.open(f"{V1}/frames/{f}.png").convert("L")) for f in ids[i:i + 16]]))
    if i % 320 == 0: print(i, flush=True)
toks = np.concatenate(toks); del enc; torch.cuda.empty_cache()
ens = {k: 0 for k in V.VHEADS}; names = ["fin_joint_s0", "fin_joint_s1"]
for n in names:
    ck = torch.load(f"{RUN}/view/{n}/best.pt", map_location="cpu"); c = ck["config"]
    m = V.ViewHeads(d_in=1024, n_spatial=196, d=c["d"], depth=c["depth"], drop=c["drop"]).cuda().eval(); m.load_state_dict(ck["state_dict"])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        outs = [m(torch.from_numpy(toks[i:i + 128]).cuda(), still=True) for i in range(0, len(toks), 128)]
    for k in V.VHEADS:
        o = torch.cat([x[k].float() for x in outs]); ens[k] = ens[k] + (o if k == "angles" else o.softmax(-1)).cpu().numpy() / len(names)
import os
VL = pd.read_parquet("/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2017-2025_VIDEO_LEVEL.parquet", columns=["FileName", "view_class", "primary_angle", "secondary_angle"])
VL["b"] = VL.FileName.map(os.path.basename); VL = VL.drop_duplicates("b").set_index("b")
_mp = pd.read_csv(f"{V1}/private/mapping.csv").set_index("frame_id").loc[ids]
views = VL.reindex(_mp.FileName.map(os.path.basename).values)[["view_class", "primary_angle", "secondary_angle"]].fillna({"view_class": "Other"})
mp = pd.read_csv(f"{V1}/private/mapping.csv").set_index("frame_id").loc[ids]
st = pd.read_parquet("/volume/DeepCoro/experiments/cohorts/curated_v17/train_studies.parquet", columns=["uid", "dominance_target"]).drop_duplicates("uid").set_index("uid")
dom = st.dominance_target.reindex(mp.StudyInstanceUID.values).values
p_left = ens["side"][:, 0]
df = pd.DataFrame({"frame_id": ids, "dicom_view": views.view_class.values, "primary_angle": views.primary_angle.values, "secondary_angle": views.secondary_angle.values,
                   "pred_view": [V.VIEW_NAMES[c] for c in ens["projection"].argmax(1)], "p_view": ens["projection"].max(1).round(4),
                   "p_left": p_left.round(4), "side": np.where(p_left >= .8, "left", np.where(p_left <= .2, "right", "uncertain")),
                   "dominance": pd.Series(dom).map({1.0: "left", 0.0: "right"}).fillna("unknown").values})
df.to_csv(OUT, index=False); print(OUT); print(df.side.value_counts().to_dict(), df.dominance.value_counts().to_dict())
print("pred_view == DICOM view:", round((df.pred_view == df.dicom_view).mean(), 3))
print(pd.crosstab(df.dicom_view, df.side).to_string())
