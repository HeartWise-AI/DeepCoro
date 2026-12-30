"""v24 stage C, step 1 (Robert 2026-12-20 ET "Ok"): the v4 segmentation teacher labels the MHI v3 key frames locally (no API).

Frames: /media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3/frames (6,600 anonymized curated-TRAIN frames), minus the faint-frame
filter (collim.csv: drop if (inner_flat > .6 and dark_vessel < 15) or dark_vessel < 11).
Side and projection: pvc2 view classifier (as blind_read/side_view.py): side = left if p_left >= .8, right if <= .2, else uncertain.
Dominance: curated_v17 train_studies.dominance_target via the private mapping (local only, never written out).
Teacher: v4 = view+side conditioned MiT-B2, seeds 0-2 (seg_train/mitb2_cond_mhiN_seed{k}/best.pt), mean of softmax at 512,
as blind_read/v4_infer.py. Side rule: classes not allowed for the side/dominance (segments25.allowed_cats) set to 0, renormalised.
Uncertain-side frames are not labelled (listed in side_view.csv).
Outputs (new folder, nothing existing is changed), OUT = v3/v4_teacher_v1:
  side_view.csv           frame_id, pred_view, p_view, p_left, side, dominance, keep, labelled  (no identifiers)
  masks/<frame_id>.png    uint8 class ids 0-25 at 512 x 512 (argmax after the side rule)
  soft224_uint8.npy       [n_labelled, 26, 224, 224] uint8 = round(255 * prob), area-resized; row order = labelled rows of side_view.csv
  DONE                    written last
Usage: python v4_label_v3.py <cuda device> [N for smoke test]"""
import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import os, sys, numpy as np, pandas as pd, torch, torch.nn.functional as F, segmentation_models_pytorch as smp
from PIL import Image
DEV = sys.argv[1]; NSMOKE = int(sys.argv[2]) if len(sys.argv) > 2 else 0
P = "/volume/DeepCoro/experiments/nb3_arcade_pilot"; SEG = f"{P}/seg_train"; sys.path.insert(0, P); from segments25 import allowed_cats
V3 = "/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3"
OUT = f"{V3}/v4_teacher_v1" + ("_smoke" if NSMOKE else "")
RUN = "/media/data1/datasets/DeepCoro/procedure_classifier_retrain_20261209/train_v0/runs/20261212-1300-pvc2_jepa_v2"
VIEWS = ['AP', 'AP Caudal', 'AP Cranial', 'LAO Caudal', 'LAO Cranial', 'LAO Lateral', 'LAO Straight', 'Other', 'RAO Caudal', 'RAO Cranial', 'RAO Lateral', 'RAO Straight']
assert not os.path.exists(f"{OUT}/DONE"), f"{OUT} already done"
os.makedirs(f"{OUT}/masks", exist_ok=True)
torch.cuda.set_device(int(DEV))

# frames and the faint-frame filter
co = pd.read_csv(f"{V3}/collim.csv")
co["keep"] = ~(((co.inner_flat > .6) & (co.dark_vessel < 15)) | (co.dark_vessel < 11))
if NSMOKE: co = co.head(NSMOKE)
ids = co.frame_id.tolist()
print("frames", len(co), "kept", int(co.keep.sum()), flush=True)

# side + projection (pvc2), all frames
sys.path.insert(0, f"{RUN}/code/view"); import view_common as V; import pvc2_common as C
@torch.no_grad()
def enc_still(enc, frames):
    x = torch.stack([C.to_clip(np.repeat(f[None], C.N_FRAMES, 0)) for f in frames]).half().cuda().float()
    with torch.autocast("cuda", dtype=torch.float16): tok = enc(C.normalize(x))
    return C.reduce_tokens(tok.float(), still=True).half().cpu().numpy()
enc = C.load_encoder("cuda"); toks = []
for i in range(0, len(ids), 16):
    toks.append(enc_still(enc, [np.array(Image.open(f"{V3}/frames/{f}.png").convert("L")) for f in ids[i:i + 16]]))
    if i % 800 == 0: print("side", i, flush=True)
toks = np.concatenate(toks); del enc; torch.cuda.empty_cache()
ens = {k: 0 for k in V.VHEADS}
for n in ["fin_joint_s0", "fin_joint_s1"]:
    ck = torch.load(f"{RUN}/view/{n}/best.pt", map_location="cpu"); c = ck["config"]
    m = V.ViewHeads(d_in=1024, n_spatial=196, d=c["d"], depth=c["depth"], drop=c["drop"]).cuda().eval(); m.load_state_dict(ck["state_dict"])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        outs = [m(torch.from_numpy(toks[i:i + 128]).cuda(), still=True) for i in range(0, len(toks), 128)]
    for k in V.VHEADS:
        o = torch.cat([x[k].float() for x in outs]); ens[k] = ens[k] + (o if k == "angles" else o.softmax(-1)).cpu().numpy() / 2
mp = pd.read_csv(f"{V3}/private/mapping.csv").set_index("frame_id").loc[ids]
st = pd.read_parquet("/volume/DeepCoro/experiments/cohorts/curated_v17/train_studies.parquet", columns=["uid", "dominance_target"]).drop_duplicates("uid").set_index("uid")
dom = pd.Series(st.dominance_target.reindex(mp.StudyInstanceUID.values).values).map({1.0: "left", 0.0: "right"}).fillna("unknown").values
vw = pd.read_csv(f"{V3}/views.csv").set_index("frame_id").reindex(ids)
p_left = ens["side"][:, 0]
sd = pd.DataFrame({"frame_id": ids, "pred_view": [V.VIEW_NAMES[c] for c in ens["projection"].argmax(1)], "p_view": ens["projection"].max(1).round(4),
                   "primary_angle": vw.primary_angle.values, "secondary_angle": vw.secondary_angle.values,
                   "p_left": p_left.round(4), "side": np.where(p_left >= .8, "left", np.where(p_left <= .2, "right", "uncertain")),
                   "dominance": dom, "keep": co.keep.values})
sd["labelled"] = sd.keep & sd.side.isin(["left", "right"])
print("side", sd.side.value_counts().to_dict(), "labelled", int(sd.labelled.sum()), flush=True)

# v4 teacher, 3 seeds
src = open(f"{SEG}/official_arcade/score_official.py").read(); i0 = src.index("class Cond"); j0 = src.index("def raw(")
ALLOW = np.zeros((2, 26), bool); ALLOW[0, [0] + allowed_cats("left")] = True; ALLOW[1, [0] + allowed_cats("right")] = True  # as v4_infer.py
exec(src[i0:j0])
ms = []
for k in (0, 1, 2):
    m = Cond(); m.load_state_dict(torch.load(f"{SEG}/mitb2_cond_mhiN_seed{k}/best.pt", map_location="cpu")); ms.append(m.cuda().eval())
L = sd[sd.labelled].reset_index(drop=True)
soft = np.lib.format.open_memmap(f"{OUT}/.soft224_uint8.npy.tmp", mode="w+", dtype=np.uint8, shape=(len(L), 26, 224, 224))
for b in range(0, len(L), 16):
    r = L.iloc[b:b + 16]
    X = np.stack([np.array(Image.open(f"{V3}/frames/{f}.png").convert("L").resize((512, 512)), np.float32) / 255. for f in r.frame_id])
    pv = [v if v in VIEWS else "Other" for v in r.pred_view]
    CT = np.array([[float(s == "right"), VIEWS.index(v), a / 90, b_ / 90] for s, v, a, b_ in
                   zip(r.side, pv, r.primary_angle.fillna(0), r.secondary_angle.fillna(0))], np.float32)
    allow = np.zeros((len(r), 26), np.float32)
    for q, (s, d) in enumerate(zip(r.side, r.dominance)): allow[q, [0] + allowed_cats(s, d)] = 1
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pr = torch.stack([m(torch.from_numpy(X)[:, None].cuda(), torch.from_numpy(CT).cuda()).float().softmax(1) for m in ms]).mean(0)
    pr = pr * torch.from_numpy(allow).cuda()[:, :, None, None]; pr = pr / pr.sum(1, keepdim=True).clamp_min(1e-6)
    lab = pr.argmax(1).cpu().numpy().astype(np.uint8)
    soft[b:b + len(r)] = (F.interpolate(pr, size=(224, 224), mode="area") * 255).round().clamp(0, 255).byte().cpu().numpy()
    for f, x in zip(r.frame_id, lab): Image.fromarray(x).save(f"{OUT}/masks/{f}.png")
    if b % 800 == 0: print("v4", b, "/", len(L), flush=True)
soft.flush(); del soft
os.replace(f"{OUT}/.soft224_uint8.npy.tmp", f"{OUT}/soft224_uint8.npy")
sd.drop(columns=["primary_angle", "secondary_angle"]).to_csv(f"{OUT}/side_view.csv", index=False)
open(f"{OUT}/DONE", "w").write(f"labelled {len(L)} of {len(sd)} frames\n")
print("DONE", OUT, len(L), flush=True)
