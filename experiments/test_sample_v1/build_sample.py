"""Draw the fixed 1,000-study test sample (prereg.md). Private ids go only to step3/test_sample_20261225. Prints counts only."""
import json, os, sys
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jepa_v21_seg"))
import numpy as np, pandas as pd, score_v21 as S, score_heldout2025 as H25
ST = S.ST; O = ST / "test_sample_20261225"; NEED = {0: 100, 1: 200, 2: 200}; rng = np.random.default_rng(20261225)
def draw(C, bad):
    thr = np.array([50 if g == "left_main" else 70 for g in S.SEGS]); n = (C["Y"] >= thr).sum(1)
    d = pd.DataFrame(dict(uid=C["uids"], pid=C["pid"], n=n, st=np.digitize(n, [1, 3]))); d = d[~d.pid.isin(bad)]
    d = d.iloc[rng.permutation(len(d))].drop_duplicates("pid"); print("available after exclusions", d.st.value_counts().sort_index().to_dict())
    p = pd.concat([d[d.st == k].iloc[:v] for k, v in NEED.items()]); assert len(p) == 500; return p
T = S.build("test", ["v19"]); man = pd.read_csv("/media/data1/datasets/DeepCoro/labelbox_reader_study_v1/manifest_private.csv", usecols=["StudyInstanceUID"]).StudyInstanceUID.astype(str)
rp = {p for u, p in zip(T["uids"], T["pid"]) if u in set(man)}; print("test studies", len(T["uids"]), "reader-study patients left out", len(rp)); a = draw(T, rp)
C = H25.build({"v19": ST / "v21_heldout2025/out_v19/predictions.parquet"}); b = draw(C, rp | set(a.pid))
bag = {str(r["StudyInstanceUID"]): r["FileNames"] for f in (S.BAGS["test"], H25.H / "val_2025_heldout_bags.json") for r in json.load(open(f))["studies"]}
for k, d in (("test", a), ("y2025", b)):
    f = O / f"bags_{k}.json"; assert not f.exists(); f.write_text(json.dumps({"studies": [{"StudyInstanceUID": u, "FileNames": bag[u]} for u in d.uid]})); os.chmod(f, 0o600); d.to_parquet(O / f"sample_{k}.parquet")
print("sampled", len(a), len(b), "segments abnormal per study", round(a.n.mean(), 2), round(b.n.mean(), 2)); print("SAMPLE_DONE")
