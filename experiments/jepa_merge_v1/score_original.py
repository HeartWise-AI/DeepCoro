"""Independent check of score_merge.py: the unmodified scorer used for v21-v24 (jepa_v21_seg/score_v21.py main), 2,000 patient bootstraps, on the full validation set.
score_merge.py used np.std, which is NaN when one bootstrap draw has no positives; the agreed score's own definition (score_v21.py) is nanstd(ddof=1)."""
import sys; from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jepa_v21_seg")); import score_v21 as S
O = Path("/volume/DeepCoro/experiments/step3/merge_v1")
for r in "AB": S.REGISTRY[r] = {"val": (O / f"{r}_full_predictions.parquet", None)}
sys.argv = ["score_v21.py", "--split", "val", "--out", str(O / "original_scorer.json"), "--boot", "2000", "v19", "A", "B"]; S.main()
