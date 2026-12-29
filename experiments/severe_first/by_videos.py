"""Severe segments found by number of diagnostic videos and by sides filmed (Robert, 2026-12-29: run from 5 views?). Validation, crops-only, one common cut at 5.5% false alarms and the live-rule cuts."""
exec(open("tune_threshold.py").read().split("def balanced")[0]); L = json.load(open("thresholds_severe_crops_only.json"))["shown_severe_crops_only"]
v = pd.read_parquet("/volume/DeepCoro/experiments/cohorts/curated_v21/val_studies.parquet"); v["u"] = v.uid.astype(str); s = pd.read_parquet("/volume/DeepCoro/experiments/cohorts/curated_v21/side_lookup_v21.parquet"); print("side columns", list(s.columns)); k = [c for c in s if "ile" in c][0]; w = "main_structure_name"; S = dict(zip(s[k].astype(str), s[w])); print(s[w].value_counts().to_dict())
v["n"] = v.files.map(len); v["sides"] = v.files.map(lambda f: tuple(sorted({str(S.get(str(x), "?")) for x in f}))); e["n"] = e.u.map(v.set_index("u").n); e["sides"] = e.u.map(v.set_index("u").sides)
cut = np.quantile(new[~y], 1 - .055); fl = new >= cut; live = np.array([L[g] is not None and x > L[g] for g, x in zip(seg, new)])
def show(m, t):
    p = pid[m & y]; r = np.random.default_rng(0); a, b = np.bincount(p, fl[m & y], n), np.bincount(p, minlength=n); W = np.stack([np.bincount(r.integers(0, n, n), minlength=n) for _ in range(500)]).astype(float); c = np.percentile((W @ a) / (W @ b), [2.5, 97.5]); print(f"{t:26s} exams {e.u[m].nunique():5d} severe {int((m & y).sum()):5d} | found {100*fl[m & y].mean():.0f}% [{100*c[0]:.0f}, {100*c[1]:.0f}] false alarms {100*fl[m & ~y].mean():.1f}% | live rule found {100*live[m & y].mean():.0f}% false {100*live[m & ~y].mean():.1f}%")
N = e.n.to_numpy()
for a, b in ((1, 2), (3, 3), (4, 4), (5, 5), (6, 6), (7, 7), (8, 9), (10, 20)): show((N >= a) & (N <= b), f"{a}-{b} videos")
for q in e.sides.value_counts().index[:5]: show(np.array([x == q for x in e.sides]), "sides " + "+".join(q))
two = np.array([len([z for z in x if z in ("0", "1", "0.0", "1.0", "L", "R", "left", "right", "Left", "Right", "Left Coronary", "Right Coronary")]) == 2 for x in e.sides])
for t, m in (("both sides, 1-4", two & (N < 5)), ("both sides, 5+", two & (N >= 5)), ("one side, 1-4", ~two & (N < 5)), ("one side, 5+", ~two & (N >= 5))): show(m, t)
