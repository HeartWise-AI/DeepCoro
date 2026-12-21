"""LOCAL ONLY (never sent anywhere): key frames for training a view classifier (seed 1 sample, so mostly different patients from the NB3 set). Anonymized MHI angiography key frames for Nano Banana 3 labelling (Robert 2026-12-12: ~2,000 key frames, retrain, test on ARCADE).
Source: cohorts/curated_v17 TRAIN split only (curated diagnostic videos). One study per patient, one random video per study (seed 0).
Key frame = argmax of the 5-frame-smoothed dye score (integrated_data.dye_score, same peak as the DeepCoro peak_s* sampling).
Anonymization: pixels only -> 512x512 grayscale PNG, no DICOM/AVI metadata; burned-in text masked (border band + corner boxes, see mask());
random 16-hex filename; mapping (random id -> StudyInstanceUID, FileName, frame) only in OUT/private (chmod 700/600), never sent.
Usage: export_keyframes.py N [OUT]"""
import sys, os, uuid, json, numpy as np, pandas as pd, cv2
sys.path.insert(0, "/volume/DeepCoro/experiments/step3"); from integrated_data import dye_score
N = int(sys.argv[1]); OUT = sys.argv[2]
C = "/volume/DeepCoro/experiments/cohorts/curated_v17"
st = pd.read_parquet(f"{C}/train_studies.parquet", columns=["uid", "Split", "patient_id_anon"]).rename(columns={"uid": "StudyInstanceUID"})
vid = pd.read_parquet(f"{C}/train_videos.parquet")
assert set(st.Split) == {"train"}, st.Split.unique()
rng = np.random.default_rng(0)
st = st.sample(frac=1, random_state=1).drop_duplicates("patient_id_anon")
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
    f = files[rng.integers(len(files))]; cap = cv2.VideoCapture(f); fr = []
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
out = pd.concat([done, pd.DataFrame(rows)]); out.to_csv(mp, index=False); os.chmod(mp, 0o600)
print("frames", len(out))
