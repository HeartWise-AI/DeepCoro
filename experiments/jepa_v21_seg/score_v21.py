"""v21 scorer (GOAL.md step 1): every target of the v21 campaign for any set of DeepCORO models, one cohort, one bootstrap.

Targets (GOAL.md T1-T8):
  T1 stenosis binary   macro AUROC, 18 segments (LM >= 50, others >= 70), pred = {g}_bin          (as paired_macro_v19.py)
  T2 stenosis %        mean over 17 segments (LVP excluded) of Pearson r, ICC(A,1) and MAE (percentage points); all segments
                       and imaged segments (v17_prep/imaged_mask.py), pred = {g}_sev                (as r_icc.py)
  T3 FFR / T4 iFR      prox/mid LAD measurements (strict_labels.parquet, eligible_corrected_<split>): binary AUROC of the
                       modality's own abnormal logit (FFR <= .80, iFR <= .89), pooled FFR+iFR AUROC (= released "pressure"),
                       and continuous Pearson r, MAE, ICC(A,1) of the predicted value ({ffr, ifr}) vs the measured value
  T5 CTO, T7 calcification, thrombus   AUPRC macro (segments with >= 10 positives) / micro, 18 segments (score_lesions.py)
  T6 occluded          epicardial (12 segments), non-CABG, imaged, finite label: >= 99% vs < 99%, AUROC and AUPRC;
                       score = P(occluded) when the model has it, else P(CTO) (v16 convention)
Cohort: canonical corrected-eligible studies of the frozen bags of the split (test: curated_test_bags_v1; val: curated_v17
val bags), intersection of all models' predictions (same rows for every model). CABG: occluded_test rule on the bag videos.
Bootstrap: patient level, B replicates (default 2,000), seed 0, one stream shared by all models; paired deltas vs the FIRST model.
Usage: score_v21.py --split val|test --out results/<name>.json MODEL [MODEL ...]   (MODEL = name, see REGISTRY)
  --test-ok is required for --split test (test is read for LOCKED models only; never used to choose anything).
"""
import argparse, ctypes, json, sys, time
from pathlib import Path
ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)  # host THP stall fix (HANDOFF 2026-12-14 15:31 ET)
import numpy as np, pandas as pd
from scipy.stats import rankdata

E = Path("/volume/DeepCoro/experiments"); ST = E / "step3"; LES = E / "lesions_v1"
sys.path[:0] = [str(ST), str(ST / "v17_prep"), str(ST / "occlusion_template_v1"), str(LES)]
import benchmark_study as B, imaged_mask, common as OT, score_lesions as SL
import labels_2017_2024 as L1724  # 2017-2024 label rows; the original parquet was deleted 2026-12-21

CANON = (E / "cohorts/canonical_v1.parquet", "dae79cfa55bccc143f2cd136fec894ba02ad6793c3f15a46cf43d4823b16e648")
BAGS = {"test": ST / "curated_test_bags_v1/bags.json", "val": E / "cohorts/curated_v17/val_bags.json"}
SEGS = list(B.STENOSIS_SEGMENTS); S17 = [g for g in SEGS if g != "lvp"]
LESIONS = ("calcif", "thrombus", "cto")
REGISTRY = {  # name -> split -> (main predictions, optional separate lesion table)
    "v16": {"val": (ST / "integrated_v16_distill_run1/epoch_02_val/val_predictions.parquet", None),
            "test": (ST / "integrated_v16_curated_test_eval_v1/predictions/test_predictions.parquet", LES / "v16_lesion_eval_v1/test_predictions.parquet")},
    "v19": {"val": (ST / "integrated_v19_occluded_v16e2_run1/epoch_02_val/val_predictions.parquet", None),
            "test": (ST / "integrated_v19_curated_test_eval_v1/predictions/test_predictions.parquet", LES / "v19_lesion_eval_v1/test_predictions.parquet")},
    "v20": {"val": (ST / "integrated_v20_distill3_run1/epoch_02_val/val_predictions.parquet", None)},
    "NEW_e0": {"val": (ST / "integrated_v21_NEW_run1/epoch_00_val/val_predictions.parquet", None)},  # v21 arm NEW, epoch 0
    "NEW_e1": {"val": (ST / "integrated_v21_NEW_run1/epoch_01_val/val_predictions.parquet", None)},  # v21 arm NEW, epoch 1
    "NEW_e2": {"val": (ST / "integrated_v21_NEW_run1/epoch_02_val/val_predictions.parquet", None)},  # v21 arm NEW, epoch 2
    "V21CTL_e0": {"val": (ST / "integrated_v21_CTL_run1/epoch_00_val/val_predictions.parquet", None)},  # v21 arm CTL, epoch 0
    "V21CTL_e1": {"val": (ST / "integrated_v21_CTL_run1/epoch_01_val/val_predictions.parquet", None)},  # v21 arm CTL, epoch 1
    "V21CTL_e2": {"val": (ST / "integrated_v21_CTL_run1/epoch_02_val/val_predictions.parquet", None)},  # v21 arm CTL, epoch 2
    "DESC_e0": {"val": (ST / "integrated_v21_DESC_run1/epoch_00_val/val_predictions.parquet", None)},  # v21 arm DESC, epoch 0
    "DESC_e1": {"val": (ST / "integrated_v21_DESC_run1/epoch_01_val/val_predictions.parquet", None)},  # v21 arm DESC, epoch 1
    "DESC_e2": {"val": (ST / "integrated_v21_DESC_run1/epoch_02_val/val_predictions.parquet", None)},  # v21 arm DESC, epoch 2
    "NEW_lock": {"val": (ST / "integrated_v21_NEW_run1/epoch_00_val/val_predictions.parquet", None),
                 "test": (ST / "integrated_v21_NEW_curated_test_eval_v1/predictions/test_predictions.parquet", LES / "v21_lesion_eval_v1/test_NEW/lesions.parquet")},
    "CTL_lock": {"val": (ST / "integrated_v21_CTL_run1/epoch_01_val/val_predictions.parquet", None),
                 "test": (ST / "integrated_v21_CTL_curated_test_eval_v1/predictions/test_predictions.parquet", LES / "v21_lesion_eval_v1/test_CTL/lesions.parquet")},
    "DESC_lock": {"val": (ST / "integrated_v21_DESC_run1/epoch_02_val/val_predictions.parquet", None),
                  "test": (ST / "integrated_v21_DESC_curated_test_eval_v1/predictions/test_predictions.parquet", LES / "v21_lesion_eval_v1/test_DESC/lesions.parquet")},
    "V22_e0": {"val": (ST / "integrated_v22_run1/epoch_00_val/val_predictions.parquet", None)},  # v22 epoch 1 of 10
    "V22_e1": {"val": (ST / "integrated_v22_run1/epoch_01_val/val_predictions.parquet", None)},  # v22 epoch 2 of 10
    "V22_e2": {"val": (ST / "integrated_v22_run1/epoch_02_val/val_predictions.parquet", None)},  # v22 epoch 3 of 10
    "V22_e3": {"val": (ST / "integrated_v22_run1/epoch_03_val/val_predictions.parquet", None)},  # v22 epoch 4 of 10
    "V22_e4": {"val": (ST / "integrated_v22_run1/epoch_04_val/val_predictions.parquet", None)},  # v22 epoch 5 of 10
    "V22_e5": {"val": (ST / "integrated_v22_run1/epoch_05_val/val_predictions.parquet", None)},  # v22 epoch 6 of 10
    "V22_e6": {"val": (ST / "integrated_v22_run1/epoch_06_val/val_predictions.parquet", None)},  # v22 epoch 7 of 10
    "V22_e7": {"val": (ST / "integrated_v22_run1/epoch_07_val/val_predictions.parquet", None)},  # v22 epoch 8 of 10
    "V22_e8": {"val": (ST / "integrated_v22_run1/epoch_08_val/val_predictions.parquet", None)},  # v22 epoch 9 of 10
    "V22_e9": {"val": (ST / "integrated_v22_run1/epoch_09_val/val_predictions.parquet", None)},  # v22 epoch 10 of 10
    "V23_e0": {"val": (ST / "integrated_v23_run1/epoch_00_val/val_predictions.parquet", None)},  # v23 epoch 1 of 9
    "V23_e1": {"val": (ST / "integrated_v23_run1/epoch_01_val/val_predictions.parquet", None)},  # v23 epoch 2 of 9
    "V23_e2": {"val": (ST / "integrated_v23_run1/epoch_02_val/val_predictions.parquet", None)},  # v23 epoch 3 of 9
    "V23_e3": {"val": (ST / "integrated_v23_run1/epoch_03_val/val_predictions.parquet", None)},  # v23 epoch 4 of 9
    "V23_e4": {"val": (ST / "integrated_v23_run1/epoch_04_val/val_predictions.parquet", None)},  # v23 epoch 5 of 9
    "V23_e5": {"val": (ST / "integrated_v23_run1/epoch_05_val/val_predictions.parquet", None)},  # v23 epoch 6 of 9
    "V23_e6": {"val": (ST / "integrated_v23_run1/epoch_06_val/val_predictions.parquet", None)},  # v23 epoch 7 of 9
    "V23_e7": {"val": (ST / "integrated_v23_run1/epoch_07_val/val_predictions.parquet", None)},  # v23 epoch 8 of 9
    "V23_e8": {"val": (ST / "integrated_v23_run1/epoch_08_val/val_predictions.parquet", None)},  # v23 epoch 9 of 9
    "V24_e0": {"val": (ST / "integrated_v24_run1/epoch_00_val/val_predictions.parquet", None)},  # v24 epoch 1 of 4
    "V24_e1": {"val": (ST / "integrated_v24_run1/epoch_01_val/val_predictions.parquet", None)},  # v24 epoch 2 of 4
    "V24_e2": {"val": (ST / "integrated_v24_run1/epoch_02_val/val_predictions.parquet", None)},  # v24 epoch 3 of 4
    "V24_e3": {"val": (ST / "integrated_v24_run1/epoch_03_val/val_predictions.parquet", None)},  # v24 epoch 4 of 4
    "CTL_e0": {"val": (ST / "integrated_v24v25_ctl_run1/epoch_00_val/val_predictions.parquet", None)},  # v24 control epoch 1 of 4
    "CTL_e1": {"val": (ST / "integrated_v24v25_ctl_run1/epoch_01_val/val_predictions.parquet", None)},  # v24 control epoch 2 of 4
    "CTL_e2": {"val": (ST / "integrated_v24v25_ctl_run1/epoch_02_val/val_predictions.parquet", None)},  # v24 control epoch 3 of 4
    "CTL_e3": {"val": (ST / "integrated_v24v25_ctl_run1/epoch_03_val/val_predictions.parquet", None)},  # v24 control epoch 4 of 4
    "L_v3": {"val": (ST / "integrated_v3_crop320x4_run1/epoch_01_val/val_predictions.parquet", None)},  # lineage: epoch that fed the next version
    "L_v4": {"val": (ST / "integrated_v4_curated_peak_s2_run1/epoch_01_val/val_predictions.parquet", None)},  # lineage: epoch that fed the next version
    "L_v6": {"val": (ST / "integrated_v6_curated_peak_s2_mse_run1/epoch_01_val/val_predictions.parquet", None)},  # lineage: epoch that fed the next version
    "L_v8": {"val": (ST / "integrated_v8_curated_peak_s2_mse_long_run1/epoch_00_val/val_predictions.parquet", None)},  # lineage: epoch that fed the next version
    "L_v9": {"val": (ST / "integrated_v9_curated_peak_s2_mse_weakseg_run1/epoch_00_val/val_predictions.parquet", None)},  # lineage: epoch that fed the next version
    "L_v11": {"val": (ST / "integrated_v11_lesionhead_run1/epoch_01_val/val_predictions.parquet", None)},  # lineage: epoch that fed the next version
    "L_v13": {"val": (ST / "integrated_v13_unified_run1/epoch_00_val/val_predictions.parquet", None)},  # lineage: epoch that fed the next version
    "L_v14": {"val": (ST / "integrated_v14_lesionpooler_run1/epoch_02_val/val_predictions.parquet", None)},  # lineage: epoch that fed the next version
    "L_v15": {"val": (ST / "integrated_v15_anchor_postpci_run1/epoch_01_val/val_predictions.parquet", None)},  # lineage: epoch that fed the next version
    "L_v16": {"val": (ST / "integrated_v16_distill_run1/epoch_02_val/val_predictions.parquet", None)},  # lineage: epoch that fed the next version
    "s2_v19+v4masks": {"val": (Path(__file__).resolve().parent / "diag/s2_new_val_predictions_scorer.parquet", None)},  # screen S2, zero training
}


def load_model(name, split):
    main, les = REGISTRY[name][split]
    p = pd.read_parquet(main)
    if "StudyInstanceUID" in p.columns: p = p.set_index("StudyInstanceUID")
    p.index = p.index.astype(str); out = {}
    for g in SEGS:
        for k in ("sev", "bin"):
            out[f"{g}_{k}"] = p.get(f"{g}_{k}")
        for l in LESIONS:
            out[f"{g}_{l}"] = p.get(f"{g}_lesion_{l}")
        out[f"{g}_occ"] = p.get(f"{g}_occluded")
    for k in ("ffr", "ifr", "ffr_logit", "ifr_logit"):
        out[k] = p.get(k)
    out = pd.DataFrame({k: (v if v is not None else np.nan) for k, v in out.items()}, index=p.index)
    if les is not None:  # separate lesion extraction table ({g}_calcif_binary, {g}_thrombus, {g}_cto)
        t = pd.read_parquet(les)
        if "StudyInstanceUID" in t.columns: t = t.set_index("StudyInstanceUID")
        t.index = t.index.astype(str); t = t.reindex(out.index)
        out = out.assign(**{f"{g}_{l}": t[f"{g}_{c}"] for g in SEGS for l, c in (("calcif", "calcif_binary"), ("thrombus", "thrombus"), ("cto", "cto"))})
    return out.astype(float), main


# ---------------- fast metrics (sklearn-identical definitions) ----------------
def auroc(y, s):
    y = np.asarray(y, bool); n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(s); return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(y, s):  # = sklearn.metrics.average_precision_score
    y = np.asarray(y, float); P = y.sum()
    if P == 0 or P == len(y): return np.nan
    o = np.argsort(-np.asarray(s), kind="mergesort"); ys, ss = y[o], np.asarray(s)[o]
    last = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]
    tp = np.cumsum(ys)[last]; fp = (last + 1) - tp
    prec = tp / (tp + fp); rec = tp / P
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def icc_a1(x, y):
    d = np.stack([x, y], 1); n, k = d.shape; gm = d.mean()
    msr = k * ((d.mean(1) - gm) ** 2).sum() / (n - 1); msc = n * ((d.mean(0) - gm) ** 2).sum() / (k - 1)
    sse = ((d - d.mean(1, keepdims=True) - d.mean(0, keepdims=True) + gm) ** 2).sum(); mse = sse / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def pearson(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else np.nan


def cont(x, y):
    m = np.isfinite(x) & np.isfinite(y); x, y = x[m], y[m]
    return {"r": pearson(x, y), "icc_a1": icc_a1(x, y) if len(x) > 2 else np.nan, "mae": float(np.mean(np.abs(x - y))) if len(x) else np.nan}


# ---------------- cohort ----------------
def build(split, names, common_bags=None):
    labels = B.read_labels(B.DEFAULT_LABELS); canon = B.load_canonical_cohort(*CANON)
    frozen = json.load(open(BAGS[split]))["studies"]
    expected = [str(r["StudyInstanceUID"]) for r in frozen if str(r["StudyInstanceUID"]) in canon.index
                and canon.loc[str(r["StudyInstanceUID"]), f"eligible_corrected_{split}"]]
    if common_bags:  # v25: score every model on the studies that also have a bag in this file (same studies, same imaged / CABG accounting)
        keep = {str(r["StudyInstanceUID"]) for r in json.load(open(common_bags))["studies"]}; expected = [u for u in expected if u in keep]
    preds, paths = {}, {}
    for n in names:
        preds[n], paths[n] = load_model(n, split)
    co, common = B.align_frozen_cohorts({n: B.join_cohort(B.read_predictions(paths[n]), labels, split, canon)[0] for n in names}, expected)
    uids = sorted(map(str, common)); c = next(iter(co.values())); c = c.assign(uid=c.uid.astype(str))
    Y = np.full((len(uids), len(SEGS)), np.nan)
    for j, g in enumerate(SEGS):
        Y[:, j] = c[c.group.eq(g)].set_index("uid").target.reindex(uids).to_numpy(float)
    pid = c.drop_duplicates("uid").set_index("uid").patient_id_anon.astype(str).reindex(uids).to_numpy()
    img = imaged_mask.build(bags=str(BAGS[split])).reindex(uids)[S17].fillna(True).astype(bool).to_numpy()
    # CABG (occluded_test rule on the bag videos)
    m = L1724.read(["FileName", "StudyInstanceUID", "CABG", "PONTAGES", "main_structure_name"])
    m = m[m.FileName.astype(str).str.len() > 0]; mf = m.drop_duplicates("FileName").set_index("FileName")
    graft = set(m.loc[m.main_structure_name.eq("Graft"), "StudyInstanceUID"])
    ex = pd.DataFrame([(str(s["StudyInstanceUID"]), f) for s in frozen for f in s["FileNames"]], columns=["uid", "FileName"]).join(
        mf[["CABG", "PONTAGES", "StudyInstanceUID"]], on="FileName")
    fl = pd.DataFrame({"h": ex.CABG.astype(str).str.contains(r"[1-9] pontage|sans pr", regex=True), "p": ex.PONTAGES.fillna(0) > 0,
                       "g": ex.StudyInstanceUID.isin(graft)}).groupby(ex.uid).any().any(axis=1)
    cabg = fl.reindex(uids).fillna(False).to_numpy(bool)
    # lesions (score_lesions labels + canonical cohort)
    ll = SL.labels(); ll = ll.loc[ll.index.astype(str).isin(uids)]
    ll, _ = SL.apply_canonical_cohort(ll, canon, split); ll.index = ll.index.astype(str); ll = ll.reindex(uids)
    LY = {l: ll[[f"{g}_{c}" for g in SL.SEGS]].to_numpy(float) for l, c in (("calcif", "calcif_binary"), ("thrombus", "thrombus"), ("cto", "cto"))}
    # pressure (prox / mid LAD, strict labels)
    pl = pd.read_parquet(ST / "physiology_canonical_geometry_v1/strict_labels.parquet")
    pl = pl[(pl.Split == split) & pl[f"eligible_corrected_{split}"] & pl.position.isin(["prox_lad", "mid_lad"])]
    pl = pl[pl.StudyInstanceUID.astype(str).isin(uids)].copy(); pos = {u: i for i, u in enumerate(uids)}
    pl["row"] = pl.StudyInstanceUID.astype(str).map(pos)
    P = {n: preds[n].reindex(uids) for n in names}
    return dict(uids=uids, Y=Y, pid=pid, img=img, cabg=cabg, LY=LY, pl=pl, P=P, paths={n: str(p) for n, p in paths.items()})


def metrics(C, n, idx, prow):
    """All targets for model n on study multiset idx (prow: pressure rows of that multiset)."""
    p = C["P"][n]; Y = C["Y"][idx]; o = {}
    # T1
    bins = p[[f"{g}_bin" for g in SEGS]].to_numpy(float)[idx]; a = []
    for j, g in enumerate(SEGS):
        ok = np.isfinite(Y[:, j]); a.append(auroc(Y[ok, j] >= (50 if g == "left_main" else 70), bins[ok, j]))
    o["T1_macro_auroc18"] = float(np.mean(a)); o["T1_macro_auroc17"] = float(np.mean(a[:-1]))
    o.update({f"seg_auroc_{g}": float(v) for g, v in zip(SEGS, a)})
    yy, ss = [], []  # micro AUROC: all (study, segment) pairs pooled, 17 segments (LVP out, as macro17)
    for j, g in enumerate(SEGS[:-1]):
        ok = np.isfinite(Y[:, j]) & np.isfinite(bins[:, j]); yy.append(Y[ok, j] >= (50 if g == "left_main" else 70)); ss.append(bins[ok, j])
    o["T1_micro_auroc17"] = auroc(np.concatenate(yy), np.concatenate(ss))  # per segment, bootstrapped (Robert 2026-12-15: always report distal, D, OM, PDA, LVP)
    # T2
    sev = p[[f"{g}_sev" for g in S17]].to_numpy(float)[idx]; IM = C["img"][idx]
    for tag, use_img in (("all", False), ("imaged", True)):
        rs, ics, maes = [], [], []
        for j in range(17):
            m = np.isfinite(Y[:, j]) & np.isfinite(sev[:, j]) & (IM[:, j] if use_img else True)
            x, y = sev[m, j], Y[m, j]; rs.append(pearson(x, y)); ics.append(icc_a1(x, y)); maes.append(float(np.mean(np.abs(x - y))))
        o[f"T2_r17_{tag}"] = float(np.nanmean(rs)); o[f"T2_icc17_{tag}"] = float(np.nanmean(ics)); o[f"T2_mae17_{tag}"] = float(np.nanmean(maes))
        if tag == "imaged":
            o["T2_r_imaged_per_segment"] = dict(zip(S17, map(float, rs)))
            o.update({f"seg_r_{g}": float(v) for g, v in zip(S17, rs)}); o.update({f"seg_mae_{g}": float(v) for g, v in zip(S17, maes)})
            o["T2_r_distal3_imaged"] = float(np.nanmean([rs[S17.index(g)] for g in ("dist_lad", "dist_lcx", "dist_rca")]))  # headline distal r (goal: > .5)
    # T3 / T4
    pl = prow
    if len(pl) and "ffr_logit" in p and np.isfinite(p["ffr_logit"].to_numpy()).any():
        r = pl.row.to_numpy(); kind = pl.kind.to_numpy(); val = pl.value.to_numpy(float); ab = pl.abnormal.to_numpy(int)
        col = lambda c: p[c].to_numpy(float)[idx][r]  # r = position in the study multiset idx
        lg = np.where(kind == "FFR", col("ffr_logit"), col("ifr_logit"))
        pv = np.where(kind == "FFR", col("ffr"), col("ifr"))
        o["T3T4_pressure_pooled_auroc"] = auroc(ab, lg)
        for k, t in (("FFR", "T3_ffr"), ("iFR", "T4_ifr")):
            m = kind == k; ok = m & (val >= .40) & (val <= 1.00)  # plausibility rule for continuous metrics (2026-12-15, results/baselines_val.md)
            c = cont(pv[ok], val[ok])
            o[f"{t}_auroc"] = auroc(ab[m], lg[m]); o[f"{t}_r"] = c["r"]; o[f"{t}_mae"] = c["mae"]; o[f"{t}_icc"] = c["icc_a1"]
            for pos in ("prox_lad", "mid_lad"):  # per wire position (Robert 2026-12-15: split per vessel)
                mp = m & (pl.position.to_numpy() == pos); okp = mp & ok; cp = cont(pv[okp], val[okp])
                o[f"{t}_auroc_{pos}"] = auroc(ab[mp], lg[mp]) if 0 < ab[mp].sum() < mp.sum() else np.nan
                o[f"{t}_r_{pos}"] = cp["r"]; o[f"{t}_mae_{pos}"] = cp["mae"]
    # T5 / T7 / thrombus
    for l in LESIONS:
        y = C["LY"][l][idx]; s = p[[f"{g}_{l}" for g in SL.SEGS]].to_numpy(float)[idx]
        if not np.isfinite(s).any(): continue
        obs = np.isfinite(y); elig = np.nansum(C["LY"][l], 0) >= 10
        per = [auprc(y[obs[:, j], j], s[obs[:, j], j]) for j in range(len(SL.SEGS))]
        o[f"{l}_auprc_macro"] = float(np.mean(np.array(per)[elig])); o[f"{l}_auprc_micro"] = auprc(y[obs], s[obs])
        o.update({f"seg_{l}_auprc_{g}": float(v) if e else np.nan for g, v, e in zip(SL.SEGS, per, elig)})  # per segment (>= 10 positives)
        pa = [auroc(y[obs[:, j], j], s[obs[:, j], j]) for j in range(len(SL.SEGS))]
        o[f"{l}_auroc_macro"] = float(np.nanmean(np.array(pa)[elig])); o[f"{l}_auroc_micro"] = auroc(y[obs], s[obs])
        o.update({f"seg_{l}_auroc_{g}": float(auroc(y[obs[:, j], j], s[obs[:, j], j])) if e else np.nan for j, (g, e) in enumerate(zip(SL.SEGS, elig))})
    # T6 occluded (epicardial)
    occ = [f"{g}_occ" for g in OT.PRIMARY]; occ = occ if np.isfinite(p[occ].to_numpy(float)).any() else [f"{g}_cto" for g in OT.PRIMARY]
    jj = [SEGS.index(g) for g in OT.PRIMARY]; Yj = Y[:, jj]; Ij = C["img"][idx][:, [S17.index(g) for g in OT.PRIMARY]]
    keep = (~C["cabg"][idx])[:, None] & Ij & np.isfinite(Yj); s = p[occ].to_numpy(float)[idx]
    o["T6_occluded_score"] = "P(occluded)" if occ[0].endswith("_occ") else "P(CTO)"
    o["T6_occluded_auroc"] = auroc(Yj[keep] >= 99, s[keep]); o["T6_occluded_auprc"] = auprc(Yj[keep] >= 99, s[keep])
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--split", required=True, choices=["val", "test"]); ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--common-bags", help="restrict the cohort to studies present in this bags json"); ap.add_argument("--test-ok", action="store_true"); ap.add_argument("models", nargs="+")
    a = ap.parse_args()
    if a.split == "test" and not a.test_ok: sys.exit("test read requires --test-ok (locked models only)")
    t0 = time.time(); C = build(a.split, a.models, a.common_bags); n = len(C["uids"])
    rows_of = {}
    for i, r in enumerate(C["pl"].row.to_numpy()): rows_of.setdefault(r, []).append(i)
    full = np.arange(n); pt = {m: metrics(C, m, full, C["pl"]) for m in a.models}
    pid = C["pid"]; up = np.unique(pid); where = {q: np.flatnonzero(pid == q) for q in up}; rng = np.random.default_rng(0)
    plr = C["pl"].reset_index(drop=True); bs = {m: [] for m in a.models}
    for b in range(a.boot):
        idx = np.concatenate([where[q] for q in rng.choice(up, len(up))])
        # pressure rows follow their study; row index remapped to the position in idx
        pr = [(k, pos) for pos, s in enumerate(idx) for k in rows_of.get(s, ())]
        prow = plr.iloc[[k for k, _ in pr]].assign(row=[pos for _, pos in pr]) if pr else plr.iloc[:0]
        for m in a.models:
            mm = metrics(C, m, idx, prow); bs[m].append({k: v for k, v in mm.items() if isinstance(v, float)})
        if b % 200 == 0: print(f"boot {b}/{a.boot} {time.time()-t0:.0f}s", flush=True)
    ref = a.models[0]; out = {"split": a.split, "n_studies": n, "n_patients": int(len(up)), "n_bootstrap": a.boot, "seed": 0,
                             "n_pressure": {"FFR": int((C["pl"].kind == "FFR").sum()), "iFR": int((C["pl"].kind == "iFR").sum()),
                                            "abnormal": int(C["pl"].abnormal.sum())},
                             "n_cabg_excluded_from_T6": int(C["cabg"].sum()), "predictions": C["paths"], "reference_for_deltas": ref, "models": {}}
    ci = lambda x: [round(float(np.nanpercentile(x, 2.5)), 4), round(float(np.nanpercentile(x, 97.5)), 4)]
    for m in a.models:
        d = pd.DataFrame(bs[m]); r = pd.DataFrame(bs[ref]); res = {}
        for k, v in pt[m].items():
            if not isinstance(v, float): res[k] = v; continue
            e = {"point": round(v, 4), "ci": ci(d[k])}
            if m != ref and k in r:
                e["minus_" + ref] = [round(v - pt[ref][k], 4), *ci(d[k] - r[k])]
                e["sd_minus_" + ref] = round(float(np.nanstd(d[k] - r[k], ddof=1)), 5)  # prereg §3 z denominator
            res[k] = e
        out["models"][m] = res
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({m: {k: v["point"] if isinstance(v, dict) else v for k, v in out["models"][m].items() if k != "T2_r_imaged_per_segment"}
                      for m in a.models}, indent=1)); print(f"SCORE_V21_DONE {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
