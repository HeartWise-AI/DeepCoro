"""Step 3 v2: heads on mask-guided EchoJEPA tokens (+ global tokens + geometry), study level.

Head-training studies come from splits the EchoJEPA encoder never trained on (val) unless --train-splits
says otherwise; test studies are only scored. Per segment: ridge regression (severity) and L2 logistic
regression (>=70%, LM >=50%), regularisation chosen by patient-grouped inner CV on training studies."""
import argparse, glob, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fit_heads import SEG2CLS, SEGS, labels, load_features, study_table, thr

GEO = ["sten_max", "sten_area", "sten_mean", "narrow_min", "narrow_med", "diam_med", "diam_p10_min", "len_max", "area_max", "conf", "agree", "n_views"]


def load_cached(paths):
    per = {}
    for p in paths:
        z = np.load(p); P, M, G, X = z["P"], z["M"], z["G"], z["X"]  # index the loaded arrays, not the lazy NpzFile
        for i, u in enumerate(z["uids"]):
            per[str(u)] = (P[i].astype(np.float32), M[i], G[i].astype(np.float32), X[i].astype(np.float32))
    return per


def load_tokens(dirs, videos):
    if all(str(d).endswith(".npz") for d in dirs):  # study-level caches from cache_tokens.py
        per = load_cached(dirs); keep = set(videos.StudyInstanceUID)
        return {u: v for u, v in per.items() if u in keep}
    rows = {}
    for d in dirs:
        for f in glob.glob(f"{d}/tok/*.npz"):
            rows[Path(f).stem] = f
    vids = videos.assign(stem=videos.FileName.map(lambda p: Path(p).name.replace(".dcm.avi", "")))
    vids = vids[vids.stem.isin(rows)]
    per_study = {}
    for uid, g in vids.groupby("StudyInstanceUID"):
        P = np.zeros((26, 1024)); M = np.zeros(26); G = []; X = np.full((26, 1024), -np.inf)
        for st in g.stem:
            z = np.load(rows[st]); m = z["mass"]; p = z["pooled"].astype(np.float32)
            P += p * m[:, None]; M += m; G.append(z["glob"].astype(np.float32))
            seen = m > 0.5  # class covers at least half a token in this video
            X[seen] = np.maximum(X[seen], p[seen])
        X[~np.isfinite(X)] = 0
        per_study[uid] = (P / np.maximum(M, 1e-6)[:, None], M, np.mean(G, 0), X)
    return per_study


# Neighbouring SYNTAX classes whose tokens are added as context (lesions near segment boundaries are often
# segmented as the adjacent segment).
CONTEXT = {"dist_lad": [7, 11, 12], "dist_lcx": [13, 15, 24, 17], "dist_rca": [2, 4, 20], "mid_lcx": [15, 24], "pda": [3]}
VARIANT = {"maxpool": False, "context": False}


def design(per_study, geo, uids, s):
    cls = SEG2CLS[s]; X = []
    for u in uids:
        P, M, G, Xmax = per_study[u]; w = M[cls]
        E = (P[cls] * w[:, None]).sum(0) / max(w.sum(), 1e-6)
        parts = [E, G, [np.log1p(w.sum())]]
        if VARIANT["maxpool"]: parts.append(Xmax[cls].max(0))
        if VARIANT["context"]:
            for c in CONTEXT.get(s, []): parts += [P[c], [np.log1p(M[c])]]
        g = [geo.get(f"{c}_{k}", pd.Series(dtype=float)).get(u, np.nan) for c in cls[:1] for k in GEO]
        X.append(np.concatenate(parts + [np.nan_to_num(np.array(g, float), nan=-1)]))
    return np.array(X)


def fit(X, y, groups, kind):
    grid = [0.1, 1, 10, 100, 1000] if kind == "reg" else [1e-4, 1e-3, 1e-2, 1e-1]
    best, bs = None, -np.inf
    for a in grid:
        sc = []
        for tr, va in GroupKFold(4).split(X, y, groups):
            m = make_pipeline(StandardScaler(), PCA(256, random_state=0), Ridge(alpha=a) if kind == "reg" else LogisticRegression(C=a, max_iter=3000, class_weight="balanced"))
            m.fit(X[tr], y[tr])
            if kind == "reg": sc.append(pearsonr(y[va], m.predict(X[va]))[0] if y[va].std() > 0 else 0)
            else: sc.append(roc_auc_score(y[va], m.predict_proba(X[va])[:, 1]) if 0 < y[va].sum() < len(va) else 0.5)
        if np.mean(sc) > bs: best, bs = a, np.mean(sc)
    m = make_pipeline(StandardScaler(), PCA(256, random_state=0), Ridge(alpha=best) if kind == "reg" else LogisticRegression(C=best, max_iter=3000, class_weight="balanced"))
    return m.fit(X, y), best, bs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tok", nargs="+", required=True); ap.add_argument("--train-geo", nargs="+", required=True)
    ap.add_argument("--test-tok", nargs="+", required=True); ap.add_argument("--test-geo", nargs="+", required=True)
    ap.add_argument("--train-videos", nargs="+", required=True); ap.add_argument("--test-videos", required=True)
    ap.add_argument("--train-splits", default="val"); ap.add_argument("--out", default="heads_v2")
    ap.add_argument("--segments", default=",".join(SEGS)); ap.add_argument("--maxpool", action="store_true"); ap.add_argument("--context", action="store_true")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(exist_ok=True)
    VARIANT.update(maxpool=a.maxpool, context=a.context)
    trv = pd.concat([pd.read_parquet(f) for f in a.train_videos]); tev = pd.read_parquet(a.test_videos)
    tr_tok, te_tok = load_tokens(a.train_tok, trv), load_tokens(a.test_tok, tev)
    gtr, pcas = study_table(load_features(a.train_geo).reset_index(drop=True)); gte, _ = study_table(load_features(a.test_geo).reset_index(drop=True), pcas)
    Ltr = labels(list(tr_tok)); Ltr = Ltr[Ltr.Split.isin(a.train_splits.split(","))]; Lte = labels(list(te_tok))
    print("train studies", len(Ltr), "test studies", len(Lte), flush=True)
    pred = pd.DataFrame(index=Lte.index); res = []
    for s in a.segments.split(","):
        Xtr, Xte = design(tr_tok, gtr, Ltr.index, s), design(te_tok, gte, Lte.index, s)
        y = Ltr[f"{s}_stenosis"].fillna(0).values; yt = Lte[f"{s}_stenosis"].fillna(0).values
        mr, ar, cvr = fit(Xtr, y, Ltr.patient_id_anon.values, "reg"); pred[f"{s}_sev"] = mr.predict(Xte)
        b = (y >= thr(s)).astype(int); bt = (yt >= thr(s)).astype(int)
        if 5 <= b.sum():
            mc, ac, cva = fit(Xtr, b, Ltr.patient_id_anon.values, "clf"); pred[f"{s}_bin"] = mc.predict_proba(Xte)[:, 1]
        else:
            pred[f"{s}_bin"] = pred[f"{s}_sev"]; cva = np.nan
        r = pearsonr(yt, pred[f"{s}_sev"])[0]; auc = roc_auc_score(bt, pred[f"{s}_bin"]) if 0 < bt.sum() < len(bt) else np.nan
        res.append(dict(segment=s, pearson=r, auroc=auc, cv_pearson=cvr, cv_auroc=cva, alpha=ar, prev_test=bt.mean(), n_train_pos=int(b.sum())))
        print(f"{s:15s} test r={r:.3f} auroc={auc:.3f} | inner-cv r={cvr:.3f} auroc={cva:.3f}", flush=True)
    r = pd.DataFrame(res); print("macro AUROC", r.auroc.mean().round(4))
    r.to_csv(out / "test_metrics.csv", index=False); pred.to_parquet(out / "test_predictions.parquet")


if __name__ == "__main__":
    main()
