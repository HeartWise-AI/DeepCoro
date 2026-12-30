"""prereg_combo.md. python combo210.py cuda:1"""
import sys; DV0 = sys.argv[1]; assert DV0 not in ("cuda:0", "cuda:2")
S = open("/volume/DeepCoro/experiments/nb3_arcade_pilot/seg_train/v5/names210.py").read(); S = S[:S.index("m = Cond(ENC, None).to(DEV).eval(); m.load_state_dict(torch.load(f\"{V}/runs/names40_A3")].replace("runs/names210", "runs/combo210"); exec(S)
from common17 import GX
SB = np.array([9, 10, 11, 12, 14, 15, 24]); isb = np.isin(np.arange(256), SB); g5 = [list(GX).index(k) for k in ("D1", "D2", "om1", "om2", "bx")]
def probs(m):
    P = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(VX), 8): P.append(m(torch.from_numpy(VX[i:i + 8]).to(DEV)[:, None].float() / 255, torch.from_numpy(VC[i:i + 8]).to(DEV)).float().softmax(1).half().cpu().numpy())
    return np.concatenate(P)
def combos(a, b): return {"override": np.where(isb[b], b, a), "either": np.where(isb[a] | isb[b], b, a)}
cur = Cond(ENC, None).to(DEV).eval(); cur.load_state_dict(torch.load(f"{V}/runs/names40_A3/best.pt", map_location="cpu", weights_only=False)); pc = probs(cur); ac = pc.argmax(1).astype(np.uint8)
def sc(P):
    r, m, _ = summ(table(P, VG)); return [r["macro17"], float(np.nanmean(m[g5])), r["branch"], r["distal"], *m[g5]]
RS = {k: [] for k in ("current", "retrained", "override", "either", "average")}; RS["current"].append(sc(ac)); os.makedirs(O, exist_ok=True)
for sd_ in range(3):
    m = fit(np.arange(210), sd_, 400); torch.save(m.state_dict(), f"{O}/retrained210_s{sd_}.pt"); p = probs(m); a = p.argmax(1).astype(np.uint8); RS["retrained"].append(sc(a)); [RS[k].append(sc(v)) for k, v in combos(ac, a).items()]; RS["average"].append(sc((pc.astype(np.float32) + p).argmax(1).astype(np.uint8))); del m, p; print("seed", sd_, "done", flush=True)
out = {"columns": ["17 segments", "side branches 5", "branches 7", "distal", "D1", "D2", "OM1", "OM2", "ramus"], "arcade_val": {k: np.round(np.mean(v, 0), 4).tolist() for k, v in RS.items()}, "sd_side": {k: round(float(np.std([x[1] for x in v])), 4) for k, v in RS.items()}}
ok = [k for k in RS if out["arcade_val"][k][0] >= out["arcade_val"]["current"][0] - .005]; out["chosen"] = max(ok, key=lambda k: out["arcade_val"][k][1])
# batch 3, left-out predictions
G2 = np.zeros(256, int)
for q, cs in enumerate(SC.values()):
    for c in cs: G2[c] = G2[c] or q + 1
NM = list(SC); BR = np.isin(np.arange(20), [NM.index(b) + 1 for b in ("D1", "D2", "om1", "om2", "bx")]); OLD = P1(cur, new); REF = G2[np.stack(R[n0:])]; NW = np.zeros((3, 100, 512, 512), np.uint8)
for s_ in range(3):
    for f in range(5): NW[s_, f3 == f] = np.load(f"{V}/runs/names210/cand_f{f}_s{s_}.npz")["pred"]
d3 = pd.read_csv(f"{W3}/provenance_private.csv"); d3 = d3[d3.project.str.contains("v3")].copy(); d3["no"] = d3.created.rank(method="first").astype(int); no = d3.set_index("gk").no.reindex(K3.global_key).values
FL = {15,17,30,36,37,40,48,54,56,64,67,79,81,90,91,100,46,97,98,55,60,61,71,78,84,95,96,62,88,93}; flag = np.isin(no, list(FL)); assert flag.sum() == 30
A_ = {k: np.full((3, 100, 2), np.nan) for k in ("current", "retrained", "override", "either")}
for s_ in range(3):
    c_ = {"current": OLD, "retrained": NW[s_], **combos(OLD, NW[s_])}; g_ = {k: G2[v] for k, v in c_.items()}
    for i in range(100):
        k = (REF[i] > 0) & (g_["current"][i] > 0) & (g_["retrained"][i] > 0); b = k & BR[REF[i]]
        for n_, x in g_.items(): h = x[i] == REF[i]; A_[n_][s_, i] = [h[k].mean() if k.any() else np.nan, h[b].mean() if b.sum() >= 50 else np.nan]
Q = {k: v.mean(0) for k, v in A_.items()}; rng = np.random.default_rng(0)
def ci(x): x = x[np.isfinite(x)]; b = x[rng.integers(0, len(x), (5000, len(x)))].mean(1); return [round(float(v), 4) for v in (x.mean(), *np.percentile(b, [2.5, 97.5]))] + [len(x)]
out["batch3"] = {nm: {k: {"all": ci(v[w, 0]), "side": ci(v[w, 1]), "all-current": ci((v - Q["current"])[w, 0]), "side-current": ci((v - Q["current"])[w, 1])} for k, v in Q.items()} for nm, w in (("all 100", np.ones(100, bool)), ("70 not flagged", ~flag), ("30 flagged", flag))}
json.dump(out, open(f"{V}/combo210.json", "w"), indent=1); print("COMBO", json.dumps(out), flush=True)
