"""Adds uid (from the private mapping) and cache_sha256 to the v24 mask manifest, as the trainer requires. Counts only; the manifest stays 600 in a 700 folder."""
import json, os, hashlib, collections, pandas as pd
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)); p = f"{H}/manifest.json"; m = json.load(open(p)); R = m["samples"]
old = {r["sample_id"]: r for r in json.load(open(f"{H}/../decoder_screen/cache/manifest.json"))["samples"] if r["source"] == "mhi"}; mp = pd.read_csv("/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3/private/mapping.csv").set_index("frame_id").StudyInstanceUID.astype(str); assert mp.index.is_unique
for r in R:
    if r["source"] == "mhi": r["uid"] = old[r["sample_id"]]["uid"]
    elif r["source"] == "mhi_v3": r["uid"] = mp[r["sample_id"][3:]]
def sha(r): return hashlib.sha256(open(r["cache"], "rb").read()).hexdigest()
with ThreadPoolExecutor(2) as ex:
    for r, h in zip(R, ex.map(sha, R)): r["cache_sha256"] = h
json.dump(m, open(p + ".tmp", "w")); os.chmod(p + ".tmp", 0o600); os.replace(p + ".tmp", p)
import sys; sys.path.insert(0, "/volume/DeepCoro/experiments/step3/integrated_v24_smoke/source"); from experiment_protocol import load_canonical_cohort
c = json.load(open("/volume/DeepCoro/experiments/step3/integrated_v23_run1/run_config.json")); co = load_canonical_cohort(c["cohort_manifest"], c["canonical_cohort_sha256"])
ok = set(co.index[co.eligible_corrected_train].astype(str)); no = set(co.index[co.eligible_corrected_val | co.eligible_corrected_test].astype(str))
print("kept", collections.Counter(r["source"] for r in R if r["split"] == "train" and (r["source"] == "arcade" or r["uid"] in ok))); print("dropped", collections.Counter(r["source"] for r in R if r["split"] == "train" and r["source"] != "arcade" and r["uid"] not in ok)); print("in val or test", sum(r.get("uid") in no for r in R))
