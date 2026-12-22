import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
"""Second Labelbox branch batch, 40 frames (Robert 2026-12-22: "Yes do it prepare more"). Same source and filters as v1 (mhi_keyframes_nb3/v3, TRAIN split, anonymized,
faint-frame filter, left coronary, p_left >= .95), minus the 40 v1 and 30 blind-read frames and their studies. Random order, seed 20261223; first frames where the network
retrained on Robert's names (seed 0, names40_A3) draws >= 200 px of: intermediate branch (10), second diagonal (15), second marginal (15). Pre-fill = that network.
Use: training labels. Before training on them, they are also a check of names40_A3 (frames it never saw corrected; it drew the pre-fill, which favours it).  select2.py DEVICE"""
import sys, os, secrets, numpy as np, pandas as pd, torch
from PIL import Image, ImageDraw, ImageFont
D = sys.argv[1]; H = "/volume/DeepCoro/experiments/nb3_arcade_pilot"; V = f"{H}/seg_train/v5"; M3 = "/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3"; W = f"{H}/branch_annot/v2/work"; os.umask(0o077)
ns = {"__file__": f"{V}/train_v5.py", "__name__": "seg"}; sys.argv = ["train_v5.py", "A1", "0", D, "--smoke"]; src = open(f"{V}/train_v5.py").read(); exec(src[:src.index("AV = pd.read_csv")], ns); VW = ns["VIEWS"]
sys.argv = ["x"]; sys.path[:0] = [H, f"{H}/blind_read"]; from labelbox_blind import PAL, allowed_cats
net = ns["Cond"]("mit_b4", None).to(D).eval(); net.load_state_dict(torch.load(f"{V}/runs/names40_A3/best.pt", map_location="cpu", weights_only=False))
a = pd.read_csv(f"{M3}/v4_teacher_v2/side_view.csv"); a = a[a.labelled].reset_index(drop=True); pos = {f: i for i, f in enumerate(a.frame_id)}; XR = np.load(f"{M3}/private/raw512_labelled_order.npy", mmap_mode="r"); vw = pd.read_csv(f"{M3}/views.csv").set_index("frame_id")
mp = pd.read_csv(f"{M3}/private/mapping.csv").set_index("frame_id"); print("mapping columns", [c for c in mp]); pc = next((c for c in mp if "patient" in c.lower()), "StudyInstanceUID"); print("exclude by", pc)
used = set(pd.read_csv(f"{H}/blind_read/work/side30.csv").frame_id) | set(pd.read_csv(f"{H}/branch_annot/work/selection.csv").frame_id); ug = set(mp[pc].reindex(list(used)).dropna())
co = pd.read_csv(f"{M3}/collim.csv").set_index("frame_id"); bad = ((co.inner_flat > .6) & (co.dark_vessel < 15)) | (co.dark_vessel < 11)
s = a[(a.side == "left") & (a.p_left >= .95) & a.frame_id.isin(bad.index[~bad]) & ~a.frame_id.isin(used) & ~a.frame_id.map(mp[pc]).isin(ug)].sample(frac=1, random_state=20261223); print("candidates", len(s))
z0 = lambda x: 0. if pd.isna(x) else float(x) / 90; ST = {"intermediate": [10, 14], "second diagonal": [15, 11], "second marginal": [15, 24]}; got = {k: 0 for k in ST}; rows, M, gs, n = [], [], set(), 0
for r in s.itertuples():
    g = mp[pc].get(r.frame_id)
    if g in gs: continue
    q = vw.loc[r.frame_id]; c = [0., VW.index(r.pred_view if r.pred_view in VW else "Other"), z0(q.primary_angle), z0(q.secondary_angle)]; n += 1
    with torch.no_grad(): m = net(torch.from_numpy(np.array(XR[pos[r.frame_id]])).to(D)[None, None].float() / 255, torch.tensor([c], device=D, dtype=torch.float32)).argmax(1)[0].byte().cpu().numpy()
    f = np.array(Image.open(f"{M3}/frames/{r.frame_id}.png").convert("L").resize((512, 512))); m[(f == 0) & (np.indices(m.shape)[0] < 61) & (np.indices(m.shape)[1] < 112)] = 0; m[(m > 0) & ~np.isin(m, allowed_cats(r.side, r.dominance))] = 0
    st = next((k for k, (lim, cat) in ST.items() if got[k] < lim and (m == cat).sum() >= 200), None)
    if st is None or f[:61, :112].max() > 0: continue
    got[st] += 1; gs.add(g); rows.append(dict(frame_id=r.frame_id, stratum=st, pred_view=r.pred_view, side=r.side, dominance=r.dominance, global_key="dcsh-" + secrets.token_hex(8))); M.append(m)
    if all(got[k] == ST[k][0] for k in ST): break
print("frames looked at", n, got); K = pd.DataFrame(rows); o = np.random.default_rng(1).permutation(len(K)); K = K.iloc[o].reset_index(drop=True); M = np.stack(M)[o]; assert len(K) == 40 and K.frame_id.is_unique
# side and view printed in the black top-left box, as in the first batch
FS = [ImageFont.truetype(__import__("matplotlib").get_data_path() + "/fonts/ttf/DejaVuSans-Bold.ttf", z) for z in (11, 10, 9)]; os.makedirs(f"{W}/img", exist_ok=True); tiles = []; pal = np.zeros((256, 3)); [pal.__setitem__(c, v) for c, v in PAL.items()]
for r, m in zip(K.itertuples(), M):
    im = Image.open(f"{M3}/frames/{r.frame_id}.png").convert("L").resize((512, 512)); d = ImageDraw.Draw(im); v = vw.loc[r.frame_id]; p, q = float(v.primary_angle), float(v.secondary_angle)
    for i, t in enumerate([f"{r.side.upper()} CORONARY", str(v.view_class) if v.view_class != "Other" else "", f"{'LAO' if p >= 0 else 'RAO'} {abs(p):.0f}  {'CRA' if q >= 0 else 'CAU'} {abs(q):.0f}" if np.isfinite(p) and np.isfinite(q) else ""]): d.text((2, 3 + 18 * i), t, fill=235, font=next(f for f in FS if d.textlength(t, font=f) <= 109))
    im.save(f"{W}/img/{r.global_key}.png"); rgb = np.repeat(np.array(im)[..., None], 3, 2).astype(float); ov = rgb.copy(); b = m > 0; ov[b] = .45 * rgb[b] + .55 * pal[m[b]]; tiles.append(np.hstack([rgb, ov]).astype(np.uint8)[::2, ::2])
K.to_csv(f"{W}/selection.csv", index=False); np.save(f"{W}/prefill.npy", M); [Image.fromarray(np.vstack([np.hstack(tiles[i:i + 4]) for i in range(j, j + 20, 4)])).save(f"{W}/sheet{j // 20}.png") for j in (0, 20)]
print("views", K.pred_view.value_counts().to_dict()); print("frames with branch", {k: int(((M == c).sum((1, 2)) >= 200).sum()) for k, c in (("D1", 9), ("D2", 11), ("intermediate", 14), ("OM1", 15), ("OM2", 24), ("distal LCx", 16), ("left PL", 17))})
