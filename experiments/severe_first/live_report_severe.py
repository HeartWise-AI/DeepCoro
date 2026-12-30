"""What the live PACS-AI report (container 2.2.14, display cal2) shows as severe, against merged A crops-only under the same rule. Validation only, no training, no test data.
Live rule: a segment is shown severe when its chance output is above a per-segment cut = lowest cut with PPV >= 50% and at least 10 segments above it; no cut for D2, distal LCx, OM1, ramus. The 100% (occluded) display is left out for both models (its threshold is rechecked separately).
Cuts are set on 4/5 of the patients and scored on the other 1/5 (5 folds, 5 seeds); 95% intervals from 1,000 patient bootstrap draws."""
import json, numpy as np
src = open("tune_threshold.py").read().split("def rule(")[0]; exec(src)
live = json.load(open("thresholds_severe_crops_only.json"))["shown_severe_production_v19_2"]  # copied from data/severe_display_thresholds.json of the container; print("live cuts", {k: (None if v is None else round(v, 3)) for k, v in live.items()})
def ppv50(s, t):
    o = np.argsort(-s, kind="stable"); s, t = s[o], t[o]; c = np.cumsum(t); k = np.arange(1, len(s) + 1); last = np.r_[s[1:] != s[:-1], True]; ok = np.flatnonzero(last & (k >= 10) & (c / k >= .5))
    return None if not len(ok) else float(s[ok[-1]]) - 1e-9
def cv(s, null, match=None):
    out = np.zeros(len(s))
    for seed in range(5):
        h = (np.random.default_rng(seed).permutation(n) % 5)[pid]
        for k in segs:
            if k in null: continue
            m = seg == k
            for j in range(5):
                tr, te = m & (h != j), m & (h == j); c = ppv50(s[tr], y[tr]) if match is None else float(np.quantile(s[tr][~y[tr]], 1 - match[tr][~y[tr]].mean()))
                if c is not None: out[te] += s[te] > c
    return out / 5
nul = [k for k in segs if live[k] is None]; L = np.array([live[k] is not None and p > live[k] for k, p in zip(seg, old)], float)
D = {"production, live cuts (fitted on these exams)": L, "production, same rule, held-out": cv(old, nul), "crops-only, same rule, held-out": cv(new, nul), "crops-only, same rule, all 17 segments allowed, held-out": cv(new, []), "crops-only, same false alarms as live, held-out": cv(new, nul, L)}
r = np.random.default_rng(0); W = np.stack([np.bincount(r.integers(0, n, n), minlength=n) for _ in range(1000)]).astype(float); BR = np.isin(seg, ["D1", "D2", "om1", "om2", "bx", "pda", "posterolateral"]); nex = e.u.nunique()
def est(x, m, z=None):
    x = x if z is None else x - z; a, b = np.bincount(pid[m], x[m], n), np.bincount(pid[m], minlength=n); return [float(a.sum() / b.sum()), *map(float, np.percentile((W @ a) / (W @ b), [2.5, 97.5]))]
f = lambda t: "%.1f [%.1f, %.1f]" % tuple(100 * v for v in t); res = {}
for k, x in D.items(): res[k] = dict(found=est(x, y), false_alarms=est(x, ~y), found_branch=est(x, y & BR), ppv=float(x[y].sum() / x.sum()), fa_per_exam=float(x[~y].sum() / nex)); o = res[k]; print(f"{k:58s} found {f(o['found'])} | false alarms {f(o['false_alarms'])}, per exam {o['fa_per_exam']:.2f} | right {100*o['ppv']:.0f}% | branches {f(o['found_branch'])}")
for a, b in (("crops-only, same rule, held-out", "production, same rule, held-out"), ("crops-only, same false alarms as live, held-out", "production, live cuts (fitted on these exams)")): res[a + " MINUS " + b] = dict(found=est(D[a], y, D[b]), false_alarms=est(D[a], ~y, D[b])); print(a, "MINUS", b, "| found", f(res[a + " MINUS " + b]["found"]), "| false alarms", f(res[a + " MINUS " + b]["false_alarms"]))
cut = {str(k): (None if k in nul else ppv50(new[seg == k], y[seg == k])) for k in segs}; res["crops_only_cuts_all_validation"] = cut; res["crops_only_cuts_if_allowed"] = {str(k): ppv50(new[seg == k], y[seg == k]) for k in nul}; print("crops-only cuts", cut, "| the four without a cut today would get", res["crops_only_cuts_if_allowed"])
json.dump(res, open("live_report_severe.json", "w"), indent=1)
