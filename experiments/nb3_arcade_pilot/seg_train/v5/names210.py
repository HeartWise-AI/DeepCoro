"""prereg_names210.md. python names210.py cuda:N [--smoke]   (smoke: network pre-fills stand in for labels, 3 steps, nothing about batch 3 labels is read)"""
import sys; SMK = "--smoke" in sys.argv; DVS = sys.argv[1]; assert DVS != "cuda:0", "GPU 0 is reserved"; sys.argv = ["own_curve.py", DVS, "9"]
V5 = "/volume/DeepCoro/experiments/nb3_arcade_pilot/seg_train/v5"; S5 = open(f"{V5}/own_curve.py").read(); OUTN = "runs/names210_smoke" if SMK else "runs/names210"
exec(S5[:S5.index("jobs = [")].replace("runs/own_curve", OUTN))
sys.path.insert(0, "/volume/DeepCoro/experiments/step3"); from integrated_model import SEGMENT_CLASSES as SC
W3 = f"{B}/v3/work"; K3 = pd.read_csv(f"{W3}/selection.csv"); PF = np.load(f"{W3}/prefill_uploaded.npy"); n0 = N_; assert len(K3) == 100
mx = list(mx); mc = list(mc)
for i, r in enumerate(K3.itertuples()):
    e = PF[i].astype(np.uint8) if SMK else np.load(f"{W3}/export/{r.global_key}.npz")["mask"]; q = s.iloc[ix[r.frame_id]]; w = vw.loc[r.frame_id]; right = int(r.side == "right")
    p = np.array(Image.open(f"{M}/v3/v4_teacher_v2/masks/{r.frame_id}.png")).astype(np.uint8); l = np.zeros_like(p); v = p > 0
    if e.any(): d, (iy, ixx) = edt(e == 0, return_indices=True); near = e[iy, ixx]; l[v & (d <= 12)] = near[v & (d <= 12)]
    o = (e > 0) & ~v; far = edt(~v) > 6; l[o & far] = e[o & far]; l[o & ~far] = IGN; l[EDGE] = IGN; l[~AL[right][l]] = IGN
    mx.append(np.array(XR[ix[r.frame_id]])); mc.append([float(right), VIEWS.index(q.pred_view if q.pred_view in VIEWS else "Other"), z0(w.primary_angle), z0(w.secondary_angle)]); LC_.append(l); R.append(e); FR.append(r.frame_id)
mx = np.stack(mx); mc = np.array(mc, np.float32); assert len(mx) == len(LC_) == len(set(FR)) == 210
u3 = pd.read_csv("/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3/private/mapping.csv", dtype=str).set_index("frame_id").StudyInstanceUID.loc[list(K3.frame_id)]; p3 = np.array([pm.get(x, x) for x in u3]); assert len(set(p3)) == 100 and not set(p3) & set(pat)
f3 = np.empty(100, int); f3[np.random.default_rng(0).permutation(100)] = np.arange(100) % 5; T0 = time.time(); ST = 3 if SMK else 400; SEEDS = (0,) if SMK else (0, 1, 2)
P1 = lambda m, idx: np.stack([pred(m, slice(i, i + 1))[0] for i in idx]).astype(np.uint8); new = np.arange(n0, 210)
m = Cond(ENC, None).to(DEV).eval(); m.load_state_dict(torch.load(f"{V}/runs/names40_A3/best.pt", map_location="cpu", weights_only=False)); OLD = P1(m, new); z = evaluate(m)[0]; vo = [float(z["macro17"]), float(z["branch"])]; del m; print("names40_A3 ARCADE VAL", np.round(vo, 4), flush=True)
NEW = np.zeros((len(SEEDS), 100, 512, 512), np.uint8); vn = []
for si, sd in enumerate(SEEDS):
    for f in range(5):
        c_ = f"{O}/cand_f{f}_s{sd}.npz"; te = np.flatnonzero(f3 == f)
        if not os.path.exists(c_):
            tr = np.r_[np.arange(n0), new[f3 != f]]; m = fit(tr, sd, ST); z = evaluate(m)[0]; np.savez_compressed(c_, pred=P1(m, new[te]), val=[float(z["macro17"]), float(z["branch"])]); del m
        d = np.load(c_); NEW[si, te] = d["pred"]; vn.append(d["val"]); print(sd, f, np.round(d["val"], 4), round(time.time() - T0), "s", flush=True)
# scoring
G2 = np.zeros(256, int); NM = list(SC)
for q, cs in enumerate(SC.values()):
    for c in cs: G2[c] = G2[c] or q + 1
REF = G2[np.stack(R[n0:])]; OL = G2[OLD]; NW = G2[NEW]; BR = np.isin(np.arange(20), [NM.index(b) + 1 for b in ("D1", "D2", "om1", "om2", "bx")]); nS = len(SEEDS); A_ = np.full((2, 2, nS, 100), np.nan); seg = np.zeros((2, len(NM) + 1, 2)); ex = np.zeros((2, 2, nS, 100))
for i in range(100):
    for k_ in range(nS):
        k = (REF[i] > 0) & (OL[i] > 0) & (NW[k_, i] > 0); b = k & BR[REF[i]]
        for j, x in enumerate((OL[i], NW[k_, i])):
            h = x == REF[i]; A_[j, 0, k_, i] = h[k].mean() if k.any() else np.nan; A_[j, 1, k_, i] = h[b].mean() if b.sum() >= 50 else np.nan
            seg[j, :, 0] += np.bincount(REF[i][k & h], minlength=len(NM) + 1); seg[j, :, 1] += np.bincount(REF[i][k], minlength=len(NM) + 1); ok = ~EDGE
            ex[j, 0, k_, i] = ((REF[i] > 0) & (x == 0) & ok).sum() / max(((REF[i] > 0) & ok).sum(), 1); ex[j, 1, k_, i] = ((x > 0) & (REF[i] == 0) & ok).sum() / max(((x > 0) & ok).sum(), 1)
rng = np.random.default_rng(0)
def ci(x): x = x[np.isfinite(x)]; b = x[rng.integers(0, len(x), (5000, len(x)))].mean(1); return [round(float(v), 4) for v in (x.mean(), *np.percentile(b, [2.5, 97.5]))] + [len(x)]
Q = np.nanmean(A_, 2); rt = (K3.side == "right").values; vn = np.mean(vn, 0); D = Q[1] - Q[0]
out = {"smoke": SMK, "old": {"all": ci(Q[0, 0]), "branch": ci(Q[0, 1])}, "new": {"all": ci(Q[1, 0]), "branch": ci(Q[1, 1])}, "diff": {"all": ci(D[0]), "branch": ci(D[1]), "left": ci(D[0][~rt]), "right": ci(D[0][rt])}, "val_old": np.round(vo, 4).tolist(), "val_new": np.round(vn, 4).tolist(),
       "missed": np.round(ex[:, 0].mean((1, 2)), 4).tolist(), "extra": np.round(ex[:, 1].mean((1, 2)), 4).tolist(), "per_segment": {NM[j]: {"old": round(float(seg[0][j + 1, 0] / seg[0][j + 1, 1]), 3), "new": round(float(seg[1][j + 1, 0] / seg[1][j + 1, 1]), 3), "images": int(sum((REF[i] == j + 1).any() for i in range(100)))} for j in range(len(NM)) if seg[0][j + 1, 1] > 0}}
out["rule"] = {"a_all_interval_above_0": out["diff"]["all"][1] > 0, "b_branch_not_below_0": out["diff"]["branch"][0] >= 0, "c_arcade_within_.01": bool(vn[0] >= vo[0] - .01 and vn[1] >= vo[1] - .01)}; out["met"] = all(out["rule"].values())
json.dump(out, open(f"{V}/names210{'_smoke' if SMK else ''}.json", "w"), indent=1); print("RESULT", json.dumps(out), flush=True)
if out["met"] or SMK: m = fit(np.arange(210), 0, ST); torch.save(m.state_dict(), f"{O}/best.pt"); print("final network saved", flush=True)
print("DONE", round(time.time() - T0), "s", flush=True)
