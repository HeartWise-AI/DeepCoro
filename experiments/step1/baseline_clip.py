"""Step 1: per-segment AUROC / MAE / Pearson r for the DeepCORO-CLIP test predictions."""
import json, sys
import numpy as np, pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score

CSV = "/media/data1/models/DeepCoro_CLIP/zcb8cu0l_20260213-033432/inference/inference_predictions_best_epoch_-1.csv"
SEGS = ["prox_rca", "mid_rca", "dist_rca", "pda", "posterolateral", "left_main", "prox_lad", "mid_lad",
        "dist_lad", "D1", "D2", "prox_lcx", "mid_lcx", "dist_lcx", "om1", "om2", "bx", "lvp"]


def boot_ci(y, p, fn, n=1000, seed=0):
    rng = np.random.default_rng(seed); vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        try: vals.append(fn(y[i], p[i]))
        except ValueError: pass
    return np.percentile(vals, [2.5, 97.5]).tolist()


def evaluate(df):
    rows = []
    for s in SEGS:
        yb, pb = df[f"{s}_stenosis_binary_true"], df[f"{s}_stenosis_binary_pred"]
        yc, pc = df[f"{s}_stenosis_true"], df[f"{s}_stenosis_pred"]
        m = yb.notna() & pb.notna(); mc = yc.notna() & pc.notna()
        yb, pb, yc, pc = yb[m].values, pb[m].values, yc[mc].values, pc[mc].values
        pos = yc > 0
        rows.append(dict(segment=s, n=len(yb), prevalence=yb.mean(),
                         auroc=roc_auc_score(yb, pb) if 0 < yb.sum() < len(yb) else np.nan,
                         mae=np.abs(yc - pc).mean(), pearson=pearsonr(yc, pc)[0],
                         n_pos_any=int(pos.sum()),
                         pearson_pos=pearsonr(yc[pos], pc[pos])[0] if pos.sum() > 2 else np.nan,
                         pearson_ci=boot_ci(yc, pc, lambda a, b: pearsonr(a, b)[0], 300)))
    return pd.DataFrame(rows)


LABELS = "/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2017-2024_VIDEO_LEVEL_with_status_and_split.parquet"


def load_with_labels():
    """The inference CSV has no ground truth; join report labels on the first video's FileName."""
    import ast
    df = pd.read_csv(CSV)
    df["FileName"] = df.video_name.map(lambda s: ast.literal_eval(s)[0])
    lab = pd.read_parquet(LABELS, columns=["FileName", "StudyInstanceUID", "Split", "status"] + [f"{s}_stenosis" for s in SEGS])
    df = df.drop(columns=[c for c in df.columns if c.endswith("_true")]).merge(lab, on="FileName", how="inner")
    for s in SEGS:
        df[f"{s}_stenosis_true"] = df[f"{s}_stenosis"]
        df[f"{s}_stenosis_binary_true"] = (df[f"{s}_stenosis"] >= (50 if s == "left_main" else 70)).astype(float)
    return df


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "baseline_clip_metrics.csv"
    df = load_with_labels()
    for name, sub in [("all", df), ("diagnostic", df[df.status == "diagnostic"])]:
        res = evaluate(sub)
        print(f"== {name} (n={len(sub)})"); print(res.round(3).to_string())
        print("macro AUROC", round(res.auroc.mean(), 4))
        res.assign(cohort=name).to_csv(out.replace(".csv", f"_{name}.csv"), index=False)
