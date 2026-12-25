"""Queue for the merge test: waits for 24 GB free on GPU 1 or 3 (never 0 or 2), then runs prereg_merge.md steps 1-3. Validation only."""
import json, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).parent; S = Path("/volume/DeepCoro/experiments/step3"); O = S / "merge_v1"; V = S / "integrated_v19_occluded_v16e2_run1"; EV = H.parent / "jepa_v25_diagbags/eval_bags.py"
SIDES = "/volume/DeepCoro/experiments/cohorts/curated_v21/side_lookup_v21.parquet"
def say(*x): print(subprocess.check_output("TZ=America/Toronto date '+%m-%d %H:%M ET'", shell=True, text=True).strip(), *x, flush=True)
def halt(m): say("MERGE_HALT", m); sys.exit(1)
def gpu():
    ok = {1: 0, 3: 0}
    while True:
        f = dict(tuple(map(int, l.split(","))) for l in subprocess.check_output("nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits", shell=True, text=True).split("\n") if l)
        for g in ok:
            ok[g] = ok[g] + 1 if f[g] >= 24000 else 0
            if ok[g] >= 3: return g
        time.sleep(60)
v = pd.read_parquet("/volume/DeepCoro/experiments/cohorts/curated_v21/val_studies.parquet"); bag = {str(u): list(f) for u, f in zip(v.uid, v.files)}; u = sorted(bag); assert len(u) == 4647
pick = lambda s, n: sorted(np.random.default_rng(s).permutation(u)[:n].tolist()); early = pick(1, 1000); part = {"check": pick(0, 500), "early": early, "rest": sorted(set(u) - set(early))}
for k, ids in part.items(): (O / f"bags_{k}.json").write_text(json.dumps({"studies": [{"StudyInstanceUID": i, "FileNames": bag[i]} for i in ids]}))
def run(name, ck, p):
    d = O / f"{name}_{p}"
    if (d / "val_predictions.parquet").exists(): return d
    for t in range(3):
        g = gpu(); say("START", name, p, "GPU", g)
        with open(O / f"{name}_{p}.log", "a") as f: rc = subprocess.run(["nice", "-n", "10", sys.executable, str(EV), str(V), str(ck), str(O / f"bags_{p}.json"), SIDES, str(d), f"cuda:{g}"], stdout=f, stderr=subprocess.STDOUT).returncode
        if rc == 0: say("DONE", name, p); return d
        say("RETRY", name, p, "exit", rc); time.sleep(300)
    halt(f"{name} {p} failed three times")
if __name__ == "__main__":
    say("QUEUED"); d = run("v19", V / "epoch_02.pt", "check"); a = pd.read_parquet(d / "val_predictions.parquet"); b = pd.read_parquet(V / "epoch_02_val/val_predictions.parquet"); b = (b.set_index("StudyInstanceUID") if "StudyInstanceUID" in b else b); b.index = b.index.astype(str); b = b.reindex(a.index.astype(str))
    c = [x for x in a if x.endswith("_sev")]; mad = float(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)).mean()); v["u"] = v.uid.astype(str); y = v.set_index("u").reindex(a.index.astype(str)); s17 = [x for x in c if not x.startswith("lvp")]; Y = np.stack([y[x[:-4] + "_stenosis"].to_numpy(float) for x in s17], 1)
    R = lambda q: np.nanmean([np.corrcoef(q[s17[i]].to_numpy(float)[m], Y[m, i])[0, 1] for i in range(17) for m in [np.isfinite(Y[:, i])]]); dr = float(R(a) - R(b)); say("CHECK mean abs diff", round(mad, 4), "r diff", round(dr, 5))
    if mad >= .1 or abs(dr) > .0005: halt("tool does not reproduce v19.2")
    for r in "AB": run(r, O / f"merge_{r}.pt", "early")
    subprocess.run([sys.executable, str(H / "score_merge.py"), "early", "A", "B"], check=True); e = json.loads((O / "early.json").read_text()); say("EARLY r minus v19.2", {k: round(x, 4) for k, x in e.items()}); keep = [r for r in "AB" if e[r] >= 0]
    if not keep: halt("both recipes below v19.2 on the first 1,000 studies")
    for r in keep: run(r, O / f"merge_{r}.pt", "rest")
    subprocess.run([sys.executable, str(H / "score_merge.py"), "full", *keep], check=True); say("MERGE_SCORED", keep)
