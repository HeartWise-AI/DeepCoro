import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import sys, os, json, time, numpy as np, pandas as pd, torch, cv2, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
DV = sys.argv[1]; V = "/volume/DeepCoro/experiments/nb3_arcade_pilot/seg_train/v5"; S = "/volume/DeepCoro/experiments/step3/v24_prep"; HERE = f"{S}/names_teacher"; M3 = "/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3"
__file__ = f"{V}/train_v5.py"; sys.argv = ["train_v5.py", "A1", "0", DV, "--smoke"]; src = open(__file__).read(); exec(src[:src.index("AV = pd.read_csv")])
torch.set_num_threads(4); torch.cuda.set_per_process_memory_fraction(14 / 48, DV)
nets = []
for p_ in [f"{V}/runs/names40_A3/best.pt"] + [f"{V}/runs/names310/retrained310_s{q}.pt" for q in range(3)]: net = Cond("mit_b4", None).to(DEV).eval(); net.load_state_dict(torch.load(p_, map_location="cpu", weights_only=False)); nets.append(net)
HERE = f"{S}/decoder_v23e3_c310"
E = np.zeros((512, 512), np.float32); E[:20] = E[-20:] = 1; E[:, :20] = E[:, -20:] = 1
for ys in (slice(0, 61), slice(451, 512)):
    for xs in (slice(0, 112), slice(400, 512)): E[ys, xs] = 1
E = cv2.resize(E, (224, 224), interpolation=cv2.INTER_AREA) > 0
B0 = {(r["source"], r["sample_id"]): r for r in json.load(open(f"{S}/decoder_screen/cache/manifest.json"))["samples"]}; m = json.load(open(f"{S}/decoder_v23e3/manifest.json"))
s = pd.read_csv(f"{M3}/v4_teacher_v2/side_view.csv"); s = s[s.labelled].reset_index(drop=True); pos = {f: i for i, f in enumerate(s.frame_id)}; XR = np.load(f"{M3}/private/raw512_labelled_order.npy", mmap_mode="r"); vw = pd.read_csv(f"{M3}/views.csv").set_index("frame_id")
SB = torch.zeros(26, dtype=torch.bool, device=DEV); SB[[9, 10, 11, 12, 14, 15, 24]] = True
@torch.inference_mode()
def teach(im, c):
    best = None; x = torch.from_numpy(im).to(DEV)[None, None].float() / 255
    for sd in ([c[0]] if c[0] in (0, 1) else [0, 1]):
        cc = torch.tensor([[float(sd), *map(float, c[1:])]], device=DEV)
        with torch.autocast("cuda", dtype=torch.bfloat16): lo = [n(x, cc) for n in nets]
        a = lo[0].float().softmax(1); b = sum(q.float().softmax(1) for q in lo[1:]) / 3
        if best is None or a.max(1).values.mean() > best[0].max(1).values.mean(): best = (a, b)
    a, b = best; w = SB[b.argmax(1)][:, None]; p = torch.where(w, b, a)
    return F.interpolate(p, (224, 224), mode="area")[0].cpu().numpy(), float(w.float().mean()), float((a.argmax(1) != p.argmax(1)).float().mean())
def save(r, q, v3, p):
    z = dict(np.load(r["cache"])); ag = (q.max(0) >= .5).astype(np.float16)
    if v3: ag[E] = 0
    assert z["teacher_prob"].shape == q.shape; z["teacher_prob"] = q.astype(np.float16); z["agreement"] = ag; np.savez(p, **z)
LIM = int(os.environ.get("LIM", 0)); out = []; fs = []; t0 = time.time(); mp = {}; st = []
with ThreadPoolExecutor(6) as ex:
    for k, r in enumerate(m["samples"]):
        if r["source"] == "arcade": out.append(r); continue
        r0 = B0[(r["source"], r["sample_id"])]
        if r["source"] == "mhi":
            if r0["source_map"] not in mp:
                mp.clear()
                with np.load(r0["source_map"]) as z: mp[r0["source_map"]] = (z["img"].copy(), z["frame_idx"].copy())
            fi = int(r["sample_id"].rsplit("_", 1)[1]); im, fx = mp[r0["source_map"]]; assert int(fx[fi]) == r0["source_frame_index"]; im = im[fi]; im = im if im.shape == (512, 512) else cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA); c = r0["v4_cond"]
        else:
            f = r["sample_id"][3:]; q = s.iloc[pos[f]]; w = vw.loc[f]; im = np.array(XR[pos[f]]); z0 = lambda x: 0. if pd.isna(x) else float(x) / 90
            c = [float(q.side == "right"), VIEWS.index(q.pred_view if q.pred_view in VIEWS else "Other"), z0(w.primary_angle), z0(w.secondary_angle)]
        q, a_, b_ = teach(im, c); st.append((a_, b_)); p = f"{HERE}/samples/{k:05d}.npz"; fs.append(ex.submit(save, r, q, r["source"] == "mhi_v3", p)); out.append({**{x: y for x, y in r.items() if x != "cache_sha256"}, "cache": p})
        if len(fs) == 200: [f.result() for f in fs]; fs = []; print(k, round(time.time() - t0), "s", np.round(np.mean(st, 0), 4).tolist(), flush=True)
        if LIM and len(st) >= LIM: break
    [f.result() for f in fs]
if not LIM: m.update(samples=out, v24_note=m["v24_note"].replace("masks names40_A3", "masks names40_A3 + side branches from the average of retrained310_s0-2"), names_teacher="names40_A3 + c310"); json.dump(m, open(f"{HERE}/manifest.json", "w")); os.chmod(f"{HERE}/manifest.json", 0o600)
print("BUILD_DONE", len(out), "pixels taken from the retrained networks, pixels changed:", np.round(np.mean(st, 0), 4).tolist(), flush=True)
