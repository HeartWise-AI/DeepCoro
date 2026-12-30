"""Fixed cohort for the single test read (prereg_test_read.md). Private ids stay in step3/merge_v1/test_read. Prints counts only."""
import json, os, sys, hashlib
from pathlib import Path
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jepa_v21_seg"))
import pandas as pd, score_v21 as S
O = S.ST / "merge_v1/test_read"; O.mkdir(exist_ok=True); os.chmod(O, 0o700); f = O / "bags.json"; assert not f.exists(), "cohort already fixed"
T = S.build("test", ["v19"]); man = set(pd.read_csv("/media/data1/datasets/DeepCoro/labelbox_reader_study_v1/manifest_private.csv", usecols=["StudyInstanceUID"]).StudyInstanceUID.astype(str))
rp = {p for u, p in zip(T["uids"], T["pid"]) if u in man}; sp = {str(p) for k in ("test", "y2025") for p in pd.read_parquet(S.ST / f"test_sample_20261225/sample_{k}.parquet").pid}
k = [(u, p) for u, p in zip(T["uids"], T["pid"]) if p not in rp and p not in sp]; bag = {str(r["StudyInstanceUID"]): r["FileNames"] for r in json.load(open(S.BAGS["test"]))["studies"]}
print("test", len(T["uids"]), "reader-study patients", len(rp), "sample patients", len(sp), "cohort studies", len(k), "patients", len({p for _, p in k})); assert (len(k), len({p for _, p in k})) == (2148, 2048)
f.write_text(json.dumps({"studies": [{"StudyInstanceUID": u, "FileNames": bag[u]} for u, _ in k]})); os.chmod(f, 0o600); print("sha256", hashlib.sha256(f.read_bytes()).hexdigest())
