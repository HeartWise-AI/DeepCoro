"""Label-free check before scoring: v19.2 rerun vs its predictions saved 2026-11-20, and complete predictions for both models."""
import numpy as np, pandas as pd, sys
from pathlib import Path
S = Path("/volume/DeepCoro/experiments/step3"); O = S / "merge_v1/test_read"; R = lambda f: (lambda q: q.set_index("StudyInstanceUID") if "StudyInstanceUID" in q else q)(pd.read_parquet(f))
v, a, s = R(O / "v19_test/predictions.parquet"), R(O / "A_test/predictions.parquet"), R(S / "integrated_v19_curated_test_eval_v1/predictions/test_predictions.parquet")
for q in (v, a, s): q.index = q.index.astype(str)
assert len(v) == len(a) == 2148 and set(v.index) == set(a.index); c = [x for x in v if x.endswith("_sev")]; assert np.isfinite(a[c].to_numpy(float)).all() and np.isfinite(v[c].to_numpy(float)).all()
d = np.abs(v[c].to_numpy(float) - s.reindex(v.index)[c].to_numpy(float)); print("CROSSCHECK mean", d.mean(), "max", d.max(), "missing", int(np.isnan(d).sum())); sys.exit(0 if np.nanmean(d) < .1 and not np.isnan(d).any() else 1)
