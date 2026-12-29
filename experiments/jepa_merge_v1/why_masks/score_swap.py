"""Reads swap.pkl: CTO / blocked artery / stenosis / pressure per swap, weighted back to the 4,647 validation studies, plus what changed in the crops."""
import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as AP, roc_auc_score as AU
O = Path("/volume/DeepCoro/experiments/step3/merge_v1/why_masks"); z = pickle.load(open(O / "swap.pkl", "rb")); g, D = z["groups"], z["out"]; r = pd.read_parquet(O / "rows.parquet"); r.index = r.uid.astype(str); r = r.loc[list(D)]; W = r.weight.to_numpy(); nb = int(sys.argv[1]) if len(sys.argv) > 1 else 500
Y = r[[f"{x}_cto_lesion_target" for x in g]].to_numpy(float); S = r[[f"{x}_stenosis" for x in g]].to_numpy(float); OC = np.where(np.isfinite(S), S >= 99, np.nan); s = list(range(len(g))); V = list(next(iter(D.values()))["out"]); P = {v: {k: np.stack([D[u]["out"][v][k] for u in D]) for k in ("cto", "occ", "sev", "phys", "crop_att", "scal")} for v in V}; ww = np.repeat(W[:, None], len(g), 1)
def ap(y, p, w): m = np.isfinite(y); return AP(y[m], p[m], sample_weight=w[m])
def au(y, p, w): m = np.isfinite(y); return AU(y[m], p[m], sample_weight=w[m])
pid = r.patient_id_anon.astype(str).to_numpy(); up = np.unique(pid); wh = {a: np.flatnonzero(pid == a) for a in up}; rng = np.random.default_rng(0); B = [np.concatenate([wh[a] for a in rng.choice(up, len(up))]) for _ in range(nb)]; out = {}
for v in V:
    f = lambda i: (ap(Y[i], P[v]["cto"][i], ww[i]), ap(OC[i], P[v]["occ"][i], ww[i])); q = f(np.arange(len(r))); P[v]["b"] = np.array([f(i) for i in B]); out[v] = dict(cto_auprc=q[0], occ_auprc=q[1], cto_auroc=au(Y, P[v]["cto"], ww))
for v in V: out[v]["cto_minus_old"] = [out[v]["cto_auprc"] - out["AAAA"]["cto_auprc"], *np.percentile(P[v]["b"][:, 0] - P["AAAA"]["b"][:, 0], [2.5, 97.5])]; out[v]["occ_minus_old"] = [out[v]["occ_auprc"] - out["AAAA"]["occ_auprc"], *np.percentile(P[v]["b"][:, 1] - P["AAAA"]["b"][:, 1], [2.5, 97.5])]; print(f"{v:8s} CTO {out[v]['cto_auprc']:.3f} ({out[v]['cto_minus_old'][0]:+.3f} [{out[v]['cto_minus_old'][1]:+.3f},{out[v]['cto_minus_old'][2]:+.3f}])  AUROC {out[v]['cto_auroc']:.3f}  blocked {out[v]['occ_auprc']:.3f} ({out[v]['occ_minus_old'][0]:+.3f} [{out[v]['occ_minus_old'][1]:+.3f},{out[v]['occ_minus_old'][2]:+.3f}])")
rows = []
for n, u in enumerate(D):
    c = D[u]["crops"]
    for gi in s:
        a, b = [[x for x in c[m] if x[1] == gi] for m in "AN"]; va, vb = {x[0] for x in a}, {x[0] for x in b}; rows.append(dict(w=W[n], g=g[gi], cto=Y[n, gi], occ=OC[n, gi], nA=len(a), nN=len(b), top_same=(a[0][0] == b[0][0]) if a and b else np.nan, share=len(va & vb) / len(va) if va else np.nan, sideA=np.mean([x[3][2] / min(x[4]) for x in a]) if a else np.nan, sideN=np.mean([x[3][2] / min(x[4]) for x in b]) if b else np.nan, pxA=D[u]["px"]["A"][gi].max(), pxN=D[u]["px"]["N"][gi].max(), attA=P["AAAA"]["crop_att"][n, gi], attN=P["NNNN"]["crop_att"][n, gi]))
t = pd.DataFrame(rows); f = lambda d: pd.Series({k: np.average(d[k][d[k].notna()], weights=d.w[d[k].notna()]) if d[k].notna().any() else np.nan for k in ("nA", "nN", "top_same", "share", "sideA", "sideN", "pxA", "pxN", "attA", "attN")} | dict(noA=np.average(d.nA == 0, weights=d.w), noN=np.average(d.nN == 0, weights=d.w), n=len(d)))
pd.set_option("display.width", 250); print("nA/nN crops old/new; noA/noN no crop at all; top_same = main crop from the same video; share = old crop videos kept; side = crop size / frame; px = largest mask, pixels; att = attention on crops"); print(pd.DataFrame({"no CTO": f(t[t.cto == 0]), "CTO": f(t[t.cto == 1]), "blocked": f(t[t.occ == 1])}).T.round(3).to_string()); print(t.groupby("g", sort=False).apply(f, include_groups=False).round(2).to_string()); t.to_parquet(O / "crops_table.parquet"); json.dump(out, open(O / "swap_scores.json", "w"), indent=1)
