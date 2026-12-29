"""Stenosis (left main >=50%, others >=70%) AUROC and correlation, distal / branch segments and FFR/iFR per swap, weighted back to the 4,647 validation studies (exploratory)."""
import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as AU
O = Path("/volume/DeepCoro/experiments/step3/merge_v1/why_masks"); z = pickle.load(open(O / "swap.pkl", "rb")); G, D = z["groups"], z["out"]; r = pd.read_parquet(O / "rows.parquet"); r.index = r.uid.astype(str); r = r.loc[list(D)]
W = np.repeat(r.weight.to_numpy()[:, None], len(G), 1); S = r[[f"{x}_stenosis" for x in G]].to_numpy(float); Y = np.where(np.isfinite(S), S >= np.array([50 if x == "left_main" else 70 for x in G]), np.nan); V = ["AAAA", "NAAA", "NNAA", "AANN", "NNNN"]
P = {v: {k: np.stack([D[u]["out"][v][k] for u in D]) for k in ("bin", "sev", "phys")} for v in V}; I = {g: i for i, g in enumerate(G)}
DI, BR = [I[g] for g in ("dist_rca", "dist_lad", "dist_lcx")], [I[g] for g in ("D1", "D2", "om1", "om2", "bx", "pda", "posterolateral")]; NL = [i for g, i in I.items() if g != "lvp"]
def au(i, j, v):
    y, p, w = Y[i][:, j], P[v]["bin"][i][:, j], W[i][:, j]; m = np.isfinite(y); return AU(y[m], p[m], sample_weight=w[m]) if len(np.unique(y[m])) > 1 else np.nan
def cor(i, J, v):
    y, p, w = S[i][:, J], P[v]["sev"][i][:, J], W[i][:, J]; m = np.isfinite(y); y, p, w = y[m], p[m], w[m]; a, b = y - np.average(y, weights=w), p - np.average(p, weights=w); return (w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum())
def met(i, v): s = {g: au(i, I[g], v) for g in G if g != "lvp"}; n = list(G); return dict(all17=np.mean(list(s.values())), distal=np.mean([s[n[j]] for j in DI]), branch=np.mean([s[n[j]] for j in BR]), r17=cor(i, NL, v), **{f"auc_{g}": x for g, x in s.items()})
pid = r.patient_id_anon.astype(str).to_numpy(); up = np.unique(pid); wh = {a: np.flatnonzero(pid == a) for a in up}; rng = np.random.default_rng(0); B = [np.concatenate([wh[a] for a in rng.choice(up, len(up))]) for _ in range(int(sys.argv[1]))]
pt = {v: met(np.arange(len(r)), v) for v in V}; bs = {v: [met(i, v) for i in B] for v in V}; out = {}
for v in V:
    out[v] = {k: [x] + [pt[v][k] - pt["AAAA"][k], *np.nanpercentile([a[k] - b[k] for a, b in zip(bs[v], bs["AAAA"])], [2.5, 97.5])] for k, x in pt[v].items()}
    print(v, " ".join(f"{k} {a:.3f} ({d:+.3f} [{l:+.3f},{h:+.3f}])" for k, (a, d, l, h) in out[v].items() if k in ("all17", "distal", "branch", "r17", "auc_dist_lcx", "auc_D1", "auc_D2", "auc_om1", "auc_om2")))
json.dump(out, open(O / "swap_stenosis.json", "w"), indent=1)
