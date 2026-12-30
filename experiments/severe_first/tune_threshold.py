"""Robert, 2026-12-29: "The AUROC is better so u can fine tune the threshold to improve sever stenosis". Validation only, no training, no test data.
Severe = report >= 70% (left main >= 50%). One threshold per segment on the crops-only chance output; every threshold is set on 4/5 of the patients and scored on the other 1/5 (patient-grouped 5-fold, 5 seeds averaged). 95% intervals: 1,000 patient bootstrap draws of the held-out calls."""
import json, numpy as np, pandas as pd
G = "/volume/DeepCoro/experiments/step3/merge_v1"; e = pd.read_parquet("/media/data1/models/DeepCoro_Integrated/v19/exports/v19e2_val_segment_predictions_with_probs.parquet"); e["u"] = e.StudyInstanceUID.astype(str); e = e[(e.segment != "lvp") & e.reference_stenosis.notna()].reset_index(drop=True)
q = pd.read_parquet(f"{G}/why_masks/mixed_full_predictions.parquet"); q.index = q.index.astype(str); ix = pd.MultiIndex.from_frame(e[["u", "segment"]]); g = lambda s: q[[c for c in q if c.endswith(s)]].rename(columns=lambda c: c[:-len(s)]).stack().reindex(ix).to_numpy(float)
new, new_pct, old = g("_bin"), g("_sev"), e.prob_significant.to_numpy(float); flag = e.flagged_significant.to_numpy(bool); y = e.reference_stenosis.to_numpy(float) >= np.where(e.segment == "left_main", 50, 70); seg = e.segment.to_numpy(); segs = pd.unique(seg); pid, up = pd.factorize(e.patient_id_anon); n = len(up)
def balanced(s, t):
    o = np.argsort(-s); tp, fp = np.cumsum(t[o]) / t.sum(), np.cumsum(~t[o]) / (~t).sum(); return s[o][np.argmax(np.sqrt(tp * (1 - fp)))]
def rule(kind, f=None):
    def fit(s, t, ref): return balanced(s, t) if kind == "balanced" else np.quantile(s[~t], 1 - ref[~t].mean()) if kind == "same_fa" else np.quantile(s[t], 1 - f)
    return fit
def cv(s, fit):
    out = np.zeros(len(s))
    for seed in range(5):
        fold = np.random.default_rng(seed).permutation(n) % 5; h = fold[pid]
        for k in segs:
            m = seg == k
            for j in range(5): tr, te = m & (h != j), m & (h == j); out[te] += s[te] >= fit(s[tr], y[tr], flag[tr])
    return out / 5
BR = np.isin(seg, ["D1", "D2", "om1", "om2", "bx", "pda", "posterolateral"]); DI = np.char.startswith(seg.astype(str), "dist"); show = lambda x, cut: (x >= cut).astype(float)
D = {"production, shown as 70% or more": show(e.raw_sev.to_numpy(float), 42.5), "production, flag today": flag.astype(float), "crops-only, shown as 70% or more": show(new_pct, 49.), "crops-only, same false alarms as production's flag": cv(new, rule("same_fa")), "crops-only, balanced threshold": cv(new, rule("balanced")), "production, balanced threshold refitted": cv(old, rule("balanced")), "crops-only, set to find 70%": cv(new, rule("sens", .70)), "production, set to find 70%": cv(old, rule("sens", .70)), "crops-only, set to find 80%": cv(new, rule("sens", .80)), "production, set to find 80%": cv(old, rule("sens", .80))}
r = np.random.default_rng(0); W = np.stack([np.bincount(r.integers(0, n, n), minlength=n) for _ in range(1000)]).astype(float)
def rate(x, m): return np.bincount(pid[m], x[m], n), np.bincount(pid[m], minlength=n).astype(float)
def est(x, m, z=None):
    a, b = rate(x if z is None else x - z, m); v = (W @ a) / (W @ b); return float(a.sum() / b.sum()), [float(c) for c in np.percentile(v, [2.5, 97.5])]
f = lambda t: f"{100 * t[0]:.1f} [{100 * t[1][0]:.1f}, {100 * t[1][1]:.1f}]"; ref = D["production, flag today"]; res = {}
nex = len(e.u.unique())
for k, x in D.items():
    ppv = x[y].sum() / x.sum(); res[k] = dict(found=est(x, y), false_alarms=est(x, ~y), found_branch=est(x, y & BR), found_distal=est(x, y & DI), fa_branch=est(x, ~y & BR), ppv=float(ppv), fa_per_exam=float(x[~y].sum() / nex), found_vs_flag=est(x, y, ref), fa_vs_flag=est(x, ~y, ref)); o = res[k]
    print(f"{k:52s} found {f(o['found'])} | false alarms {f(o['false_alarms'])} | per exam {o['fa_per_exam']:.2f} | right when flagged {100 * ppv:.0f}% | branch {f(o['found_branch'])} distal {f(o['found_distal'])} | vs flag today: found {f(o['found_vs_flag'])}, false alarms {f(o['fa_vs_flag'])}")
for a, b in (("crops-only, balanced threshold", "production, balanced threshold refitted"), ("crops-only, set to find 70%", "production, set to find 70%"), ("crops-only, set to find 80%", "production, set to find 80%")): res[a + " MINUS " + b] = dict(found=est(D[a], y, D[b]), false_alarms=est(D[a], ~y, D[b])); print(a, "MINUS", b, "| found", f(res[a + " MINUS " + b]["found"]), "| false alarms", f(res[a + " MINUS " + b]["false_alarms"]))
a, b = D["crops-only, same false alarms as production's flag"], ref
print("per segment, same false alarms: segment n severe | found production -> crops-only | false alarms production -> crops-only"); res["segments"] = {}
for k in segs: m = seg == k; w = dict(n=int((m & y).sum()), prod=float(b[m & y].mean()), new=float(a[m & y].mean()), diff=est(a, m & y, b), fa_prod=float(b[m & ~y].mean()), fa_new=float(a[m & ~y].mean())); res["segments"][k] = w; print(f"{k:16s}{w['n']:5d} | {100*w['prod']:.0f} -> {100*w['new']:.0f} ({f(w['diff'])}) | {100*w['fa_prod']:.1f} -> {100*w['fa_new']:.1f}")
json.dump(res, open("tune_threshold.json", "w"), indent=1)
