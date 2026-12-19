"""[v3, Robert 2026-12-19 "run no 1 now" (prereg_v24 stage A): new patients only (not in v1 mapping), video choice prefers branch views
(left cranial/caudal x2 weight; never "Other" if the study has another view), views.csv written alongside. Usage: export_v3.py N]
Anonymized MHI angiography key frames for Nano Banana 3 labelling (Robert 2026-12-12: ~2,000 key frames, retrain, test on ARCADE).
Source: cohorts/curated_v17 TRAIN split only (curated diagnostic videos). One study per patient, one random video per study (seed 0).
Key frame = argmax of the 5-frame-smoothed dye score (integrated_data.dye_score, same peak as the DeepCoro peak_s* sampling).
Anonymization: pixels only -> 512x512 grayscale PNG, no DICOM/AVI metadata; burned-in text masked (border band + corner boxes, see mask());
random 16-hex filename; mapping (random id -> StudyInstanceUID, FileName, frame) only in OUT/private (chmod 700/600), never sent.
Usage: export_keyframes.py N [OUT]"""
import sys, os, uuid, json, numpy as np, pandas as pd, cv2
sys.path.insert(0, "/volume/DeepCoro/experiments/step3"); from integrated_data import dye_score
N = int(sys.argv[1]); OUT = sys.argv[2] if len(sys.argv) > 2 else "/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3"
C = "/volume/DeepCoro/experiments/cohorts/curated_v17"
st = pd.read_parquet(f"{C}/train_studies.parquet", columns=["uid", "Split", "patient_id_anon"]).rename(columns={"uid": "StudyInstanceUID"})
vid = pd.read_parquet(f"{C}/train_videos.parquet")
assert set(st.Split) == {"train"}, st.Split.unique()
rng = np.random.default_rng(0)
st = st.sample(frac=1, random_state=24).drop_duplicates("patient_id_anon")
v1 = pd.read_csv("/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v1/private/mapping.csv")
used_pat = set(pd.read_parquet(f"{C}/train_studies.parquet", columns=["uid", "patient_id_anon"]).set_index("uid").patient_id_anon.reindex(v1.StudyInstanceUID).dropna())
st = st[~st.patient_id_anon.isin(used_pat)]; print("new-patient studies", len(st), "excluded v1 patients", len(used_pat), flush=True)
VL = pd.read_parquet("/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2017-2025_VIDEO_LEVEL.parquet", columns=["FileName", "view_class", "primary_angle", "secondary_angle"])
VL["base"] = VL.FileName.map(os.path.basename); VL = VL.drop_duplicates("base").set_index("base")
BRANCH = {"LAO Cranial", "RAO Cranial", "AP Cranial", "LAO Caudal", "RAO Caudal", "AP Caudal"}
os.makedirs(f"{OUT}/frames", exist_ok=True); os.makedirs(f"{OUT}/private", exist_ok=True); os.chmod(f"{OUT}/private", 0o700)
mp = f"{OUT}/private/mapping.csv"; done = pd.read_csv(mp) if os.path.exists(mp) else pd.DataFrame(columns=["frame_id", "StudyInstanceUID", "FileName", "frame_index", "n_frames", "dye_peak"])
def mask(g):
    h, w = g.shape; m = g.copy(); b = int(0.04 * min(h, w)); m[:b] = 0; m[-b:] = 0; m[:, :b] = 0; m[:, -b:] = 0
    ch, cw = int(0.12 * h), int(0.22 * w)
    for ys in (slice(0, ch), slice(h - ch, h)):
        for xs in (slice(0, cw), slice(w - cw, w)): m[ys, xs] = 0
    return m
rows = []; uid_col = "StudyInstanceUID"
for u in st[uid_col]:
    if len(done) + len(rows) >= N: break
    if u in set(done.StudyInstanceUID): continue
    files = vid.loc[vid.StudyInstanceUID == u, "FileName"].tolist()
    if not files: continue
    vc = [VL.view_class.get(os.path.basename(x), "Other") for x in files]
    w = np.array([0.0 if v == "Other" else (2.0 if v in BRANCH else 1.0) for v in vc]); w = w if w.sum() > 0 else np.ones(len(files))
    f = files[rng.choice(len(files), p=w / w.sum())]; cap = cv2.VideoCapture(f); fr = []
    while True:
        ok, x = cap.read()
        if not ok: break
        fr.append(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY))
    cap.release()
    if len(fr) < 10: continue
    s = np.convolve([dye_score(x) for x in fr], np.ones(5) / 5, mode="same"); k = int(np.argmax(s))
    img = mask(cv2.resize(fr[k], (512, 512), interpolation=cv2.INTER_AREA)); fid = uuid.uuid4().hex[:16]
    cv2.imwrite(f"{OUT}/frames/{fid}.png", img); rows.append(dict(frame_id=fid, StudyInstanceUID=u, FileName=f, frame_index=k, n_frames=len(fr), dye_peak=float(s[k])))
    if len(rows) % 100 == 0: print(len(rows), flush=True)
    if len(rows) % 500 == 0: pd.concat([done, pd.DataFrame(rows)]).to_csv(mp, index=False); os.chmod(mp, 0o600)
out = pd.concat([done, pd.DataFrame(rows)]); out.to_csv(mp, index=False); os.chmod(mp, 0o600)
b = out.FileName.map(os.path.basename)
pd.DataFrame({"frame_id": out.frame_id.values, "view_class": VL.view_class.reindex(b).fillna("Other").values,
              "primary_angle": VL.primary_angle.reindex(b).values, "secondary_angle": VL.secondary_angle.reindex(b).values}).to_csv(f"{OUT}/views.csv", index=False)
print("frames", len(out))
