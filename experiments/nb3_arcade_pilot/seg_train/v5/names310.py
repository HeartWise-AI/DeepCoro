"""prereg_names310.md. python names310.py cuda:N [--smoke]  (smoke: pre-fills stand in for batch 4 labels, 3 steps, 1 seed)"""
import sys; SM4 = "--smoke" in sys.argv; sys.argv = ["combo210.py", sys.argv[1]]
S0 = open("/volume/DeepCoro/experiments/nb3_arcade_pilot/seg_train/v5/combo210.py").read(); exec(S0[:S0.index("RS = {k: [] for k in")])
O4 = f"{V}/runs/names310" + ("_smoke" if SM4 else ""); os.makedirs(O4, exist_ok=True, mode=0o700); W4 = f"{B}/v4/work"; K4 = pd.read_csv(f"{W4}/selection.csv"); PF4 = np.load(f"{W4}/prefill_uploaded.npy"); assert len(K4) == 100 and len(R) == 210
mx = list(mx); mc = list(mc)
for i, r in enumerate(K4.itertuples()):
    e = PF4[i].astype(np.uint8) if SM4 else np.load(f"{W4}/export/{r.global_key}.npz")["mask"]; q = s.iloc[ix[r.frame_id]]; w = vw.loc[r.frame_id]; right = int(r.side == "right")
    p = np.array(Image.open(f"{M}/v3/v4_teacher_v2/masks/{r.frame_id}.png")).astype(np.uint8); l = np.zeros_like(p); v = p > 0
    if e.any(): d, (iy, ixx) = edt(e == 0, return_indices=True); near = e[iy, ixx]; l[v & (d <= 12)] = near[v & (d <= 12)]
    o = (e > 0) & ~v; far = edt(~v) > 6; l[o & far] = e[o & far]; l[o & ~far] = IGN; l[EDGE] = IGN; l[~AL[right][l]] = IGN
    mx.append(np.array(XR[ix[r.frame_id]])); mc.append([float(right), VIEWS.index(q.pred_view if q.pred_view in VIEWS else "Other"), z0(w.primary_angle), z0(w.secondary_angle)]); LC_.append(l); R.append(e); FR.append(r.frame_id)
mx = np.stack(mx); mc = np.array(mc, np.float32); assert len(mx) == len(LC_) == len(set(FR)) == 310
u4 = pd.read_csv("/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3/private/mapping.csv", dtype=str).set_index("frame_id").StudyInstanceUID.loc[list(K4.frame_id)]; p4 = np.array([pm.get(x, x) for x in u4]); assert len(set(p4)) == 100 and not set(p4) & (set(pat) | set(p3))
f4 = np.empty(100, int); f4[np.random.default_rng(0).permutation(100)] = np.arange(100) % 5; new = np.arange(210, 310); SD = (0,) if SM4 else (0, 1, 2); ST = 3 if SM4 else 400; T0 = time.time()
CUR = P1(cur, new); OLD2 = np.zeros((len(SD), 100, 512, 512), np.uint8); NEW = OLD2.copy(); val = {"current": [sc(ac)], "combined 210": [], "combined 290": [], "retrained 290": []}
for a, sd_ in enumerate(SD):
    m = Cond(ENC, None).to(DEV).eval(); m.load_state_dict(torch.load(f"{V}/runs/combo210/retrained210_s{sd_}.pt", map_location="cpu", weights_only=False)); OLD2[a] = P1(m, new); val["combined 210"].append(sc(combos(ac, probs(m).argmax(1).astype(np.uint8))["override"])); del m
    for f in range(5):
        te = np.flatnonzero(f4 == f); c_ = f"{O4}/cand_f{f}_s{sd_}.npz"
        if not os.path.exists(c_):
            m = fit(np.r_[np.arange(210), new[f4 != f]], sd_, ST); av = probs(m).argmax(1).astype(np.uint8); np.savez_compressed(c_, pred=P1(m, new[te]), comb=sc(combos(ac, av)["override"]), ret=sc(av)); del m
        d = np.load(c_); NEW[a, te] = d["pred"]; val["combined 290"].append(d["comb"]); val["retrained 290"].append(d["ret"]); print(sd_, f, np.round(d["comb"][:2], 4), round(time.time() - T0), "s", flush=True)
G2 = np.zeros(256, int); NM = list(SC)
for q, cs in enumerate(SC.values()):
    for c in cs: G2[c] = G2[c] or q + 1
BR = np.isin(np.arange(20), [NM.index(b) + 1 for b in ("D1", "D2", "om1", "om2", "bx")]); DI = np.isin(np.arange(20), [NM.index(b) + 1 for b in ("dist_rca", "dist_lad", "dist_lcx")]); REF = G2[np.stack(R[210:])]; AR = ("current", "retrained 210", "combined 210", "retrained 290", "combined 290"); A_ = {k: np.full((len(SD), 100, 3), np.nan) for k in AR}; sg = {k: np.zeros((len(NM) + 1, 2)) for k in AR}
for a in range(len(SD)):
    P = dict(zip(AR, (CUR, OLD2[a], combos(CUR, OLD2[a])["override"], NEW[a], combos(CUR, NEW[a])["override"]))); P = {k: G2[v] for k, v in P.items()}
    for i in range(100):
        k = REF[i] > 0
        for x in P.values(): k = k & (x[i] > 0)
        for n_, x in P.items():
            h = x[i] == REF[i]; A_[n_][a, i] = [h[k].mean() if k.any() else np.nan] + [h[z_].mean() if z_.sum() >= 50 else np.nan for z_ in (k & BR[REF[i]], k & DI[REF[i]])]
            sg[n_][:, 0] += np.bincount(REF[i][k & h], minlength=len(NM) + 1); sg[n_][:, 1] += np.bincount(REF[i][k], minlength=len(NM) + 1)
rng = np.random.default_rng(0)
def ci(x): x = x[np.isfinite(x)]; b = x[rng.integers(0, len(x), (5000, len(x)))].mean(1); return [round(float(v), 4) for v in (x.mean(), *np.percentile(b, [2.5, 97.5]))] + [len(x)]
Q = {k: v.mean(0) for k, v in A_.items()}; J = (("all", 0), ("side", 1), ("distal", 2)); rt = (K4.side == "right").values; D = Q["combined 290"] - Q["current"]
out = {"smoke": SM4, "batch4": {k: {n_: ci(v[:, j]) for n_, j in J} for k, v in Q.items()}, "combined290-current": {n_: ci(D[:, j]) for n_, j in J} | {"left all": ci(D[~rt, 0]), "right all": ci(D[rt, 0])}, "retrained290-retrained210": {n_: ci((Q["retrained 290"] - Q["retrained 210"])[:, j]) for n_, j in J},
       "combined290-combined210": {n_: ci((Q["combined 290"] - Q["combined 210"])[:, j]) for n_, j in J}, "columns": ["17 segments", "side branches 5", "branches 7", "distal", "D1", "D2", "OM1", "OM2", "ramus"], "arcade_val": {k: np.round(np.mean(v, 0), 4).tolist() for k, v in val.items()},
       "per_segment": {NM[j]: {k: round(float(v[j + 1, 0] / v[j + 1, 1]), 3) for k, v in sg.items()} | {"pixels": int(sg["current"][j + 1, 1] / len(SD))} for j in range(len(NM)) if sg["current"][j + 1, 1] > 0}}
c0, c1 = out["arcade_val"]["current"], out["arcade_val"]["combined 290"]; out["rule"] = {"a": out["combined290-current"]["side"][1] > 0, "b": out["combined290-current"]["all"][1] > -.01, "c": bool(c1[1] >= c0[1] + .01 and c1[0] >= c0[0] - .005)}; out["met"] = all(out["rule"].values()); out["another_batch"] = out["retrained290-retrained210"]["side"][1] > 0
json.dump(out, open(f"{V}/names310{'_smoke' if SM4 else ''}.json", "w"), indent=1); print("RESULT", json.dumps(out), flush=True)
if out["met"] and not SM4:
    for sd_ in SD: m = fit(np.arange(310), sd_, ST); torch.save(m.state_dict(), f"{O4}/retrained310_s{sd_}.pt"); del m
    print("final networks saved", flush=True)
print("DONE", round(time.time() - T0), "s", flush=True)
