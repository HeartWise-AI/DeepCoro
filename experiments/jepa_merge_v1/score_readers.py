"""Interim: each model's % stenosis vs the median reader on the same rows, paired study bootstrap (2,000). No cath report. Aggregates only, private folder."""
import json, os, sys; from pathlib import Path; import numpy as np, pandas as pd; os.umask(0o077)
R = "/volume/DeepCoro/experiments/step3/reader_study_v1"; sys.path.insert(0, R); sys.dont_write_bytecode = True; import daily_agreement as D
O = Path(R) / "daily/ondemand/models_20261228"; B = Path(D.OUT); K = [k for k, _ in D.SEG]; s = pd.read_csv([p for p in B.rglob("export_20261228_1609ET_segments.csv")][0]); s["rd"] = s.reader.str.split("@").str[0].map(lambda x: D.NAME.get(x, x)); man = pd.read_csv(B / "manifest_private.csv"); key = man.assign(u=man.StudyInstanceUID.astype(str)).set_index("u").global_key
w = s.pivot_table(index=["global_key", "segment"], columns="rd", values="pct"); X = w.median(axis=1).rename("med").reset_index(); X["n_readers"] = w.notna().sum(axis=1).to_numpy(); M = ["v19", "A", "N", "v24"]; P = {"v19": Path(D.AI), **{m: O / f"{m}_readers/predictions.parquet" for m in M[1:]}}
rep = man.melt("global_key", [f"{k}_stenosis" for k in K], "segment", "x"); rep["segment"] = rep.segment.str.removesuffix("_stenosis"); X = X.merge(rep[rep.x.notna()][["global_key", "segment"]], on=["global_key", "segment"])  # same rows as the daily table (graded segments); values not used
for m in M:
    p = pd.read_parquet(P[m]); p = p.set_index("StudyInstanceUID") if "StudyInstanceUID" in p else p; p.index = p.index.astype(str); p = p[p.index.isin(key.index)][[f"{k}_sev" for k in K]].rename(columns=lambda c: c.removesuffix("_sev")); p["global_key"] = p.index.map(key)
    X = X.merge(p.melt("global_key", var_name="segment", value_name=m), on=["global_key", "segment"], how="left"); X[m] = X[m].clip(0, 100); assert X[m].notna().all(), m
DI = ["dist_lad", "dist_lcx", "dist_rca"]; BR = ["D1", "D2", "om1", "om2", "bx", "pda", "posterolateral", "lvp"]; seg = X.segment.to_numpy(); G = {"all": np.ones(len(X), bool), "main": ~np.isin(seg, DI + BR), "distal": np.isin(seg, DI), "branches": np.isin(seg, BR), "2+ readers": X.n_readers.to_numpy() >= 2, **{k: seg == k for k in K}}
def auc(y, p): from scipy.stats import rankdata; n = y.sum(); return (rankdata(p)[y].sum() - n * (n + 1) / 2) / (n * (~y).sum()) if 0 < n < len(y) else np.nan
V = X[M].to_numpy(float); md = X.med.to_numpy(float); st = X.global_key.to_numpy(); us = np.unique(st); ix = [np.flatnonzero(st == u) for u in us]
def f(i): return np.array([[[D.r(V[i][g[i], j], md[i][g[i]]), auc(md[i][g[i]] >= 70, V[i][g[i], j]), np.abs(V[i][g[i], j] - md[i][g[i]]).mean() if g[i].any() else np.nan] for j in range(4)] for g in G.values()])
pt = f(np.arange(len(X))); rng = np.random.default_rng(0); bs = np.array([f(np.concatenate([ix[k] for k in rng.integers(0, len(ix), len(ix))])) for _ in range(2000)]); ci = lambda x: [round(float(v), 3) for v in np.nanpercentile(x, [2.5, 97.5])]; out = dict(export="2026-12-28 16:09 ET", studies=len(us), rows=len(X), reads=int(len(s.drop_duplicates(["global_key", "rd"]))), groups={})
for a, (g, k) in enumerate(G.items()):
    e = dict(n=int(k.sum()), significant=int((md[k] >= 70).sum()))
    for t, nm in enumerate(("r", "auroc70", "abs_diff")):
        e[nm] = {m: dict(v=round(float(pt[a, j, t]), 3), ci=ci(bs[:, a, j, t])) for j, m in enumerate(M)}; e[nm]["diff"] = {f"{M[p]}-{M[q]}": [round(float(pt[a, p, t] - pt[a, q, t]), 3), *ci(bs[:, a, p, t] - bs[:, a, q, t])] for p, q in ((1, 0), (2, 0), (3, 0), (2, 1), (3, 2))}
    out["groups"][g] = e
(O / "result.json").write_text(json.dumps(out, indent=1)); print(out["studies"], "studies", out["rows"], "rows", out["reads"], "reads")
for g, e in out["groups"].items():
    print(g, "n", e["n"], ">=70:", e["significant"], *[f"{nm} " + " ".join(f"{m} {e[nm][m]['v']}{e[nm][m]['ci'] if g in ('all', 'main', 'distal', 'branches', '2+ readers') else ''}" for m in M) for nm in (("r", "auroc70", "abs_diff") if g in ("all", "main", "distal", "branches", "2+ readers") else ("r",))], sep=" | ")
    if g in ("all", "main", "distal", "branches", "2+ readers"): print("   r diff", e["r"]["diff"], "\n   auroc diff", e["auroc70"]["diff"])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C = dict(v19=("Production v19.2", "#8a8a8a", "o"), A=("Model A, old masks", "#2a5caa", "D"), N=("Model A, new masks", "#d1742c", "s"), v24=("v24", "#2e8b57", "^")); fig, ax = plt.subplots(1, 2, figsize=(14.5, 7.8), gridspec_kw=dict(width_ratios=[1, 1.15], wspace=.48)); g5 = [("all", "All segments"), ("main", "Main segments"), ("distal", "Distal segments"), ("branches", "Branches"), ("2+ readers", "Segments with 2+ reads")]
for i, (g, n) in enumerate(g5):
    for j, m in enumerate(M): e = out["groups"][g]["r"][m]; y = i + (j - 1.5) * .17; ax[0].plot(e["ci"], [y, y], color=C[m][1], lw=2); ax[0].scatter(e["v"], y, color=C[m][1], marker=C[m][2], s=42, zorder=3, label=C[m][0] if i == 0 else None); ax[0].text(e["ci"][1] + .008, y, f"{e['v']:.2f}", va="center", fontsize=8.5)
ax[0].set_yticks(range(5), [f"{n}\n(n={out['groups'][g]['n']})" for g, n in g5]); ax[0].set_title("By group, with 95% interval", fontsize=11)
for i, (k, n) in enumerate(D.SEG):
    v = [out["groups"][k]["r"][m]["v"] for m in M]; ax[1].plot([min(v), max(v)], [i, i], color="#dddddd", lw=3, zorder=1); [ax[1].scatter(x, i, color=C[m][1], marker=C[m][2], s=42, zorder=3) for x, m in zip(v, M)]
ax[1].set_yticks(range(len(D.SEG)), [f"{n} ({out['groups'][k]['n']})" for k, n in D.SEG]); ax[1].set_title("By segment (number of studies)", fontsize=11)
for x in ax: x.invert_yaxis(); x.set_xlabel("Correlation of % stenosis with the median reader"); x.spines[["top", "right"]].set_visible(False); x.grid(axis="x", alpha=.25)
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=4, frameon=False); fig.suptitle(f"DeepCORO models vs the readers, reader study v1, INTERIM, Dec 28, 2026: {out['reads']} reads, {out['studies']} of 400 studies\nTraining studies: v19.2 34,145; v24 25,294 seen; model A is an average of 3 trained models", fontsize=11); fig.subplots_adjust(left=.135, right=.98, top=.88, bottom=.12); fig.savefig(O / "readers_models_20261228.png", dpi=130)
