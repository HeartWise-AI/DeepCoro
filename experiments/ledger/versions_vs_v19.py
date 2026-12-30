"""Mean r (17 segments, imaged) per version and its paired difference from v19.2, from the saved test predictions; 2,000 patient bootstraps."""
import re,json,numpy as np
p='/volume/DeepCoro/experiments/step3/r_icc_all_versions_v20/r_icc.py'; s=open(p).read().split("def icc(")[0]
s=re.sub(r"MODELS = \{.*?\n(?=TABLE)", "MODELS={v:S+f'integrated_{v}_curated_test_eval_v1/predictions/test_predictions.parquet' for v in ('v4','v6','v12','v13','v15','v16','v17','v20','v19')}\n", s, flags=re.S)
exec(s)

R, uid0 = {}, None
for m, c in cohorts.items():
    c = c[c.group.isin(SEG17)]
    P = c.pivot(index='uid', columns='group', values=PRED).sort_index()
    T = c.pivot(index='uid', columns='group', values='target').reindex(P.index)[P.columns]
    pid = c.drop_duplicates('uid').set_index('uid').patient_id_anon.reindex(P.index).to_numpy()
    assert uid0 is None or (P.index == uid0).all()
    uid0 = P.index
    ok = MASK.reindex(P.index.astype(str))[list(P.columns)].fillna(True).to_numpy(bool) & P.notna().to_numpy() & T.notna().to_numpy()
    x, y = np.where(ok, P, 0.).astype(float), np.where(ok, T, 0.).astype(float)

    def score(w):
        n = w @ ok
        mx, my = w @ x / n, w @ y / n
        return float(np.mean((w @ (x * y) / n - mx * my) / np.sqrt((w @ (x * x) / n - mx**2) * (w @ (y * y) / n - my**2))))

    up, inv = np.unique(pid, return_inverse=True)
    rng = np.random.default_rng(0)  # same draws for every model, so differences are paired
    R[m] = [score(np.ones(len(x)))] + [score(np.bincount(rng.integers(len(up), size=len(up)), minlength=len(up))[inv].astype(float)) for _ in range(2000)]
R = {m: np.array(v) for m, v in R.items()}
q = lambda a: [round(float(v), 4) for v in (a[0], *np.percentile(a[1:], [2.5, 97.5]))]
json.dump({m: dict(r=q(v), diff=q(v - R['v19'])) for m, v in R.items()}, open(__import__('pathlib').Path(__file__).parent / 'versions_vs_v19.json', 'w'), indent=1)
