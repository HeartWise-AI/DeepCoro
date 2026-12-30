import ctypes; ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
import sys, os, json, time, numpy as np, pandas as pd, torch, cv2, torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
DV = sys.argv[1]; V = "/volume/DeepCoro/experiments/nb3_arcade_pilot/seg_train/v5"; S = "/volume/DeepCoro/experiments/step3/v24_prep"; HERE = f"{S}/names_teacher"; M3 = "/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3"
__file__ = f"{V}/train_v5.py"; sys.argv = ["train_v5.py", "A1", "0", DV, "--smoke"]; src = open(__file__).read(); exec(src[:src.index("AV = pd.read_csv")])
torch.set_num_threads(4); torch.cuda.set_per_process_memory_fraction(8 / 48, DV)
nets = []
for w in ("A2_mit_b4_seed0", "names40_A3"): net = Cond("mit_b4", None).to(DEV).eval(); net.load_state_dict(torch.load(f"{V}/runs/{w}/best.pt", map_location="cpu", weights_only=False)); nets.append(net)
HERE = f"{S}/names_teacher"  # train_v5 source also sets HERE
E = np.zeros((512, 512), np.float32); E[:20] = E[-20:] = 1; E[:, :20] = E[:, -20:] = 1
for ys in (slice(0, 61), slice(451, 512)):
    for xs in (slice(0, 112), slice(400, 512)): E[ys, xs] = 1
E = cv2.resize(E, (224, 224), interpolation=cv2.INTER_AREA) > 0
m = json.load(open(f"{S}/decoder_screen/cache/manifest.json")); held = set(pd.read_csv("/volume/DeepCoro/experiments/nb3_arcade_pilot/branch_annot/work/selection.csv").frame_id) | set(pd.read_csv("/volume/DeepCoro/experiments/nb3_arcade_pilot/blind_read/work/side30.csv").frame_id); assert len(held) == 70
n0 = len(m["samples"]); m["samples"] = [r for r in m["samples"] if not (r["source"] == "mhi_v3" and r["sample_id"][3:] in held)]; assert n0 - len(m["samples"]) == 70, n0 - len(m["samples"])
s = pd.read_csv(f"{M3}/v4_teacher_v2/side_view.csv"); s = s[s.labelled].reset_index(drop=True); pos = {f: i for i, f in enumerate(s.frame_id)}; XR = np.load(f"{M3}/private/raw512_labelled_order.npy", mmap_mode="r"); vw = pd.read_csv(f"{M3}/views.csv").set_index("frame_id")
@torch.inference_mode()
def teach(im, c, net):
    best = None
    for sd in ([c[0]] if c[0] in (0, 1) else [0, 1]):
        with torch.autocast("cuda", dtype=torch.bfloat16): lo = net(torch.from_numpy(im).to(DEV)[None, None].float() / 255, torch.tensor([[float(sd), *map(float, c[1:])]], device=DEV))
        p = lo.float().softmax(1)
        if best is None or p.max(1).values.mean() > best.max(1).values.mean(): best = p
    return F.interpolate(best, (224, 224), mode="area")[0].cpu().numpy()
def save(r, qa, qb, v3, ps):
    z = dict(np.load(r["cache"]))
    for q, p in ((qa, ps[0]), (qb, ps[1])):
        ag = (q.max(0) >= .5).astype(np.float16)
        if v3: ag[E] = 0
        np.savez_compressed(p, image=z["image"], target=z["target"], tokens=z["tokens"], teacher_prob=q.astype(np.float16), agreement=ag)
out = {"U5": [], "U6": []}; [os.makedirs(f"{HERE}/{t}/samples", mode=0o700, exist_ok=True) for t in out]; fs = []; t0 = time.time(); mp = {}; k = 0
with ThreadPoolExecutor(8) as ex:
    for r in m["samples"]:
        if r["source"] == "arcade": [out[t].append(r) for t in out]; continue
        if r["source"] == "mhi":
            if r["source_map"] not in mp:
                mp.clear()
                with np.load(r["source_map"]) as z: mp[r["source_map"]] = (z["img"].copy(), z["frame_idx"].copy())
            fi = int(r["sample_id"].rsplit("_", 1)[1]); im, fx = mp[r["source_map"]]; assert int(fx[fi]) == r["source_frame_index"]; im = im[fi]; im = im if im.shape == (512, 512) else cv2.resize(im, (512, 512), interpolation=cv2.INTER_AREA); c = r["v4_cond"]
        else:
            f = r["sample_id"][3:]; q = s.iloc[pos[f]]; w = vw.loc[f]; im = np.array(XR[pos[f]]); z0 = lambda x: 0. if pd.isna(x) else float(x) / 90
            c = [float(q.side == "right"), VIEWS.index(q.pred_view if q.pred_view in VIEWS else "Other"), z0(w.primary_angle), z0(w.secondary_angle)]
        ps = [f"{HERE}/{t}/samples/{k:05d}.npz" for t in out]; fs.append(ex.submit(save, r, teach(im, c, nets[0]), teach(im, c, nets[1]), r["source"] == "mhi_v3", ps)); [out[t].append(dict(source=r["source"], split=r["split"], sample_id=r["sample_id"], target_kind="soft", cache=p)) for t, p in zip(out, ps)]; k += 1
        if k % 200 == 0: [f.result() for f in fs]; fs = []; print(k, round(time.time() - t0), "s", flush=True)
    [f.result() for f in fs]
for t in out: json.dump({**m, "samples": out[t], "names_teacher": t}, open(f"{HERE}/{t}/manifest.json", "w")); os.chmod(f"{HERE}/{t}/manifest.json", 0o600)
print("BUILD_DONE", k, {t: len(v) for t, v in out.items()})
