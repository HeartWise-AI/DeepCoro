"""Every threshold and display file of a DeepCORO-JEPA release, validation only, same rules as v19.2 (v19 dossier: derive_thresholds.py, fit_display_mapping.py, ppv50 severe cuts, docs/calibration/fit_severe_chance.py, stent_guard_v19). No test data is opened.
Usage: fit_release.py VAL.parquet POST.parquet|csv OUT_DIR   (run on v19.2 outputs it must reproduce the live files: check_release.py)"""
import hashlib, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
ST = Path("/volume/DeepCoro/experiments/step3"); V19 = Path("/media/data1/models/DeepCoro_Integrated/v19/evaluation"); sys.path[:0] = [str(ST), "/volume/DeepCoro/experiments/lesions_v1"]
from experiment_protocol import STENOSIS_SEGMENTS, threshold as label_cut
from score_lesions import SEGS, labels as lesion_labels
def part(f, a, b): s = f.read_text(); s = s[s.index(a):]; return s[:s.index(b)]
X = {"np": np, "pd": pd}; exec(part(V19 / "derive_thresholds.py", "def operating_points", "def confusion"), X); best, at_least = X["best_threshold"], X["at_least"]
D = {"np": np, "pd": pd}; exec(part(V19 / "fit_display_mapping.py", "W = 1 -", "d = pd.read_parquet"), D)
J = Path("/volume/wt/pab-jepa-two-mask/inference-models/DeepCORO-JEPA"); from sklearn.isotonic import IsotonicRegression
Q = {"np": np, "IsotonicRegression": IsotonicRegression}; exec(part(J / "docs/calibration/fit_severe_chance.py", "MIN_BLOCK = 50", "segments, pooled_flag"), Q)
sig = lambda x: 1 / (1 + np.exp(-np.asarray(x, float))); EPI = ["left_main", "prox_lad", "mid_lad", "dist_lad", "prox_lcx", "mid_lcx", "dist_lcx", "prox_rca", "mid_rca", "dist_rca", "pda", "posterolateral"]; NULL = ("D2", "dist_lcx", "om1", "bx")
def ppv50(s, t):
    # v26: equal probabilities stay together, so at least half of the displays really were severe. LIVE_TIES=1 splits them as the live v19 cuts did (their PPV can be 49.9%); used only by check_release.py.
    live = os.environ.get("LIVE_TIES") == "1"; o = np.argsort(-s) if live else np.argsort(-s, kind="stable"); s, t = s[o], t[o]; c, k = np.cumsum(t), np.arange(1, len(s) + 1); ok = np.flatnonzero((live | np.r_[s[1:] != s[:-1], True]) & (k >= 10) & (c / k >= .5)); return None if not len(ok) else float(s[ok[-1]]) - 1e-9
def fit(val, post):
    vs = pd.read_parquet("/volume/DeepCoro/experiments/cohorts/curated_unified_v13/val_studies.parquet"); vs = vs[~vs.uid.str.contains("::")].set_index("uid").reindex(val.index); v16 = pd.read_parquet("/volume/DeepCoro/experiments/cohorts/curated_v16/val_studies.parquet"); v16 = v16[~v16.uid.str.contains("::")].set_index("uid"); T = {}
    for k, cut in (("ffr", .80), ("ifr", .89)):
        t = v16[f"{k}_value"].dropna(); t = t[t.index.isin(val.index)]; y, p = (t <= cut).astype(int).to_numpy(), sig(val.loc[t.index, f"{k}_logit"]); T[f"{k}_abnormal_prob"] = {n: round(float(v), 4) for n, v in (("balanced", best(y, p)), ("high_sensitivity", at_least(y, p, "sensitivity")), ("high_specificity", at_least(y, p, "specificity")))}
    R = []
    for g in STENOSIS_SEGMENTS:
        r = vs[f"{g}_stenosis"].astype(float); ok = r.notna().to_numpy(); y, p = (r[ok] >= label_cut(g)).astype(int).to_numpy(), val.loc[ok, f"{g}_bin"].to_numpy(float); t = round(float(best(y, p)), 4); T[f"{g}_prob_significant"] = {"balanced": t}
        if g != "lvp": R.append(pd.DataFrame(dict(segment=g, p=p, y=y, ref=r[ok].to_numpy(), sev=val.loc[ok, f"{g}_sev"].to_numpy(float), flag=p > t, occ=val.loc[ok, f"{g}_occluded"].to_numpy(float), pat=vs.patient_id_anon[ok].to_numpy())))
    d = pd.concat(R, ignore_index=True); ll = lesion_labels().reindex(val.index)
    for name, col in (("calcif", "calcif_binary"), ("thrombus", "thrombus"), ("cto", "cto")):
        Y = ll[[f"{g}_{col}" for g in SEGS]].to_numpy(float); P = val[[f"{g}_lesion_{name}" for g in SEGS]].to_numpy(float); ok = np.isfinite(Y); y, p = Y[ok].astype(int), P[ok]; T[f"{name}_prob"] = {n: round(float(v), 4) for n, v in (("balanced", best(y, p)), ("specificity_95", at_least(y, p, "specificity", .95)), ("specificity_99", at_least(y, p, "specificity", .99)))}
        if name == "thrombus": thromb = {f"{c}": dict(found=round(float((p[y == 1] > c).mean()), 4), false=round(float((p[y == 0] > c).mean()), 5), flags=int((p > c).sum()), ppv=round(float(y[p > c].mean()), 3) if (p > c).any() else None) for c in (.2, .3, .4, .5)}
    dt, dw = v16.dominance_target.reindex(val.index), v16.dominance_weight.reindex(val.index); ok = dt.notna() & (dw >= .9); T["dominance_left_prob"] = {"balanced": round(float(best(dt[ok].astype(int).to_numpy(), sig(val.loc[ok, "dominance_logit"]))), 4)}
    z = np.clip(d.sev.to_numpy(), 0, 100); t0, kn = D["fit"](d.ref.to_numpy(), z); yc = np.digitize(d.ref, [.5, 30, 50, 70]); zc, zf = D["apply"](z, t0, kn), D["apply"](z, t0, kn, d.flag.to_numpy())
    st = lambda c: {"exact": round(float((c == yc).mean()), 4), "weighted_kappa": round(float(D["kappa"](D["conf"](yc, c))), 4), "report_ge70_shown_normal": round(float((c[yc == 4] == 0).mean()), 4), "report0_shown_normal": round(float((c[yc == 0] == 0).mean()), 4)}
    up = np.unique(d.pat); cv = []; pats = d.pat.to_numpy()
    for seed in range(3):
        f = pd.Series(pats).map(dict(zip(up, np.random.default_rng(seed).permutation(len(up)) % 5))).to_numpy(); c = np.zeros(len(z), int); cuts = []
        for k in range(5): a0, kk = D["fit"](d.ref.to_numpy()[f != k], z[f != k]); c[f == k] = D["apply"](z[f == k], a0, kk); cuts.append([a0, *kk])
        cv.append((st(c), cuts))
    display = dict(T0=float(t0), knots=[float(k) for k in kn], n=len(d), full_fit=st(zc), with_flag_rule=dict(st(zf), rows_changed_by_the_rule=int(((zc == 0) & d.flag).sum())), raw=st(np.digitize(z, [.5, 30, 50, 70])), cv={k: round(float(np.mean([c[0][k] for c in cv])), 4) for k in ("exact", "weighted_kappa")}, cv_cuts=[c[1] for c in cv])
    H = d.pat.map(lambda s: int(hashlib.sha256(s.encode()).hexdigest(), 16)); d["f2"], d["f5"] = H % 2, H % 5; severe, chance, pool = {}, {}, []
    for g, x in d.groupby("segment", sort=False):
        p, y = x.p.to_numpy(), x.y.to_numpy(float); t = None if g in NULL else ppv50(p, y); shown = np.zeros(len(x), bool)
        for f in (0, 1):
            te = x.f2.to_numpy() == f; c = None if g in NULL else ppv50(p[~te], y[~te])
            if c is not None: shown[te] = p[te] > c
        fl = x.flag.to_numpy(); q = lambda a, b: round(float(a / b), 3) if b else None
        severe[g] = dict(severe_threshold=t, significant_threshold=T[f"{g}_prob_significant"]["balanced"], n=len(x), prevalence=round(float(y.mean()), 4), cross_fitted=None if t is None else dict(displays_ge_anchor=int(shown.sum()), ppv=q(y[shown].sum(), shown.sum()), sensitivity=q(y[shown].sum(), y.sum()), specificity=q((~shown & (y == 0)).sum(), (y == 0).sum())), significant_flag_validation=dict(flags=int(fl.sum()), ppv=round(float(y[fl].mean()), 3), sensitivity=round(float(fl[y == 1].mean()), 3)))
        poss = fl & ~(p > t) if t is not None else fl; C = {}
        for n in ("f2", "f5"):
            pr = np.zeros(len(x))
            for f in sorted(x[n].unique()): te = x[n].to_numpy() == f; kx, ky = Q["knots"](*Q["cir"](p[~te], y[~te])); pr[te] = np.interp(p[te], kx, ky)
            C[n] = pr
        kx, ky = Q["knots"](*Q["cir"](p, y)); pr = C["f2"]; pool.append(pd.DataFrame(dict(pred=pr[poss], y=y[poss]))); e = Q["ece"]
        chance[g] = dict(knots=dict(prob_significant=kx, p_severe=ky), n=len(x), positives=int(y.sum()), prevalence=round(float(y.mean()), 4), possible_n=int(poss.sum()), cross_fitted=dict(ece_all=round(e(pr, y, 10), 4), ece_all_5fold=round(e(C["f5"], y, 10), 4), brier=round(float(np.mean((pr - y) ** 2)), 4), ece_possible=round(e(pr[poss], y[poss], 5), 4) if poss.sum() >= 25 else None, mean_chance_possible=round(float(pr[poss].mean()), 3) if poss.any() else None, observed_possible=round(float(y[poss].mean()), 3) if poss.any() else None))
    pf = pd.concat(pool); pf["bin"] = pd.cut(pf.pred, [0, .1, .2, .3, .4, .5, 1.01], right=False); rel = [dict(chance_bin=str(i), n=int(r.n), mean_chance=round(float(r.m), 3), observed=round(float(r.o), 3)) for i, r in pf.groupby("bin", observed=True).agg(n=("y", "size"), m=("pred", "mean"), o=("y", "mean")).iterrows()]
    o = d[d.segment.isin(EPI)]; yo = (o.ref >= 99).to_numpy(); occ = {str(c): dict(shown=int((o.occ > c).sum()), ppv=round(float(yo[o.occ > c].mean()), 4), found=round(float((o.occ > c)[yo].mean()), 4), false=round(float((o.occ > c)[~yo].mean()), 5), report_below_70=round(float((o.ref[o.occ > c] < 70).mean()), 4)) for c in (.22737, .35, .4, .45, .5, .55, .6, .65)}; occ_auroc = float((pd.Series(o.occ.to_numpy()).rank()[yo].sum() - yo.sum() * (yo.sum() + 1) / 2) / yo.sum() / (~yo).sum()); occ_false_050 = float((o.occ > .5)[~yo].mean())
    P = pd.read_parquet("/volume/DeepCoro/experiments/cohorts/curated_v15/val_post_rows.parquet"); S = [c[:-13] for c in P.columns if c.endswith("_stent_target")]; stent = None
    if post is not None:
        pp = post.reindex(P.uid.astype(str)); y = np.concatenate([P[f"{g}_stent_target"].to_numpy(float) for g in S]); p = np.concatenate([pp[f"{g}_stent"].to_numpy(float) for g in S]); m = np.isfinite(y) & np.isfinite(p); y, p = y[m].astype(int), p[m]; t = round(float(np.quantile(p[y == 0], .95)), 4); stent = dict(threshold=t, n=int(len(y)), treated=int(y.sum()), sensitivity=round(float((p[y == 1] > t).mean()), 3), ppv=round(float(y[p > t].mean()), 3), missing=int((~m & np.isfinite(np.concatenate([P[f"{g}_stent_target"].to_numpy(float) for g in S]))).sum()))
    return dict(thresholds=T, display=display, severe=severe, chance=chance, reliability=rel, occluded=dict(menu=occ, auroc=round(occ_auroc, 4), false_at_050=occ_false_050, n_occluded=int(yo.sum()), n_other=int((~yo).sum())), stent=stent, thrombus=thromb)
def read(f): x = pd.read_csv(f, dtype={"uid": str}).drop_duplicates("uid", keep="last").set_index("uid") if f.endswith(".csv") else pd.read_parquet(f); x.index = x.index.astype(str); return x
if __name__ == "__main__": O = Path(sys.argv[3]); O.mkdir(parents=True, exist_ok=True); r = fit(read(sys.argv[1]), None if sys.argv[2] == "none" else read(sys.argv[2])); (O / "fit.json").write_text(json.dumps(r, indent=1)); print("FIT_DONE", r["display"]["T0"], r["display"]["knots"], r["stent"], r["occluded"]["auroc"])
