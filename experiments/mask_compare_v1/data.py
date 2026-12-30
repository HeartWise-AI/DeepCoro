"""Images and human reference masks: 200 ARCADE validation images + 70 MHI frames corrected by Robert, left out of every mask decoder compared. No test image."""
import sys, json, re, glob, numpy as np, pandas as pd, cv2
S3 = "/volume/DeepCoro/experiments/step3"; P = "/volume/DeepCoro/experiments/nb3_arcade_pilot"; M3 = "/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3"; O = f"{S3}/mask_compare_20261228"
sys.path[:0] = [f"{S3}/integrated_v23_run1/source", f"{P}/blind_read"]
from integrated_data import CachedMasks
va = CachedMasks(f"{S3}/v24_prep/decoder_v23e3/manifest.json", "val"); I, R, S, N = [], [], [], []
for i in range(len(va)): b = va[i]; f = b["frames"].numpy(); I.append(f.reshape(-1, *f.shape[-2:])[0]); R.append(b["target"][0].numpy().astype(np.uint8)); S.append("arcade"); N.append(np.zeros((224, 224), bool))
A = sys.argv; sys.argv = ["x"]; from labelbox_blind import TOOLS; sys.argv = A
s = pd.read_csv(f"{M3}/v4_teacher_v2/side_view.csv"); s = s[s.labelled].reset_index(drop=True); pos = {f: i for i, f in enumerate(s.frame_id)}; X = np.load(f"{M3}/private/raw512_labelled_order.npy", mmap_mode="r")
img = lambda f: cv2.resize(np.array(X[pos[f]]), (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; near = lambda m: cv2.resize(m.astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST)
T = {re.sub('[^A-Za-z0-9]+', '_', v).strip('_'): c for c, v in TOOLS.items()}; K = pd.read_csv(f"{P}/branch_annot/work/selection.csv").set_index("global_key"); fr = []
for k in K.index:
    e = np.zeros((512, 512), np.uint8); fs = glob.glob(f"{P}/branch_annot/work/export/{k}__*.npy")
    if not fs: print("no export for one frame"); continue
    for f in fs: e[np.load(f)] = T[f.split("__")[1]]
    fr.append(K.loc[k].frame_id); I.append(img(fr[-1])); R.append(near(e)); S.append("mhi40"); N.append(np.zeros((224, 224), bool))
KM = pd.read_csv(f"{P}/blind_read/work/key_map.csv"); sd = pd.read_csv(f"{P}/blind_read/work/side30.csv")
for i in range(30):
    a, b = [near(np.load(f"{P}/blind_read/work/export/{g}.npz")["mask"]) for g in KM[KM.idx == i].global_key]; f = sd.frame_id[i]; fr.append(f); I.append(img(f)); R.append(a); S.append("mhi30"); N.append(a != b)  # pixels where the two corrections differ are not scored
used = {r["sample_id"][3:] for m in ("decoder_v23e3", "decoder_v23e3_c310") for r in json.load(open(f"{S3}/v24_prep/{m}/manifest.json"))["samples"] if r["source"] == "mhi_v3"}; assert not used & set(fr) and len(set(fr)) == len(fr)
np.savez_compressed(f"{O}/data.npz", image=np.stack(I).astype(np.float32), ref=np.stack(R), src=np.array(S), skip=np.stack(N)); print("images", pd.Series(S).value_counts().to_dict(), "range", float(np.max(I)), "ref classes", np.unique(np.stack(R)).tolist())
