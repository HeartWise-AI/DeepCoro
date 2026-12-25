"""Queue: waits for 24 GB free on GPU 1 or 3 (never 0 or 2), checks the tool on 20 validation studies, then predicts and scores (prereg.md)."""
import subprocess, sys, time
from pathlib import Path
H = Path(__file__).parent; S = Path("/volume/DeepCoro/experiments/step3"); O = S / "test_sample_20261225"; M = {"V23": ("integrated_v23_run1", "epoch_02.pt"), "V24": ("integrated_v24_run1", "epoch_00.pt")}
def say(*x): print(subprocess.check_output("TZ=America/Toronto date '+%m-%d %H:%M ET'", shell=True, text=True).strip(), *x, flush=True)
def gpu():
    ok = {3: 0, 1: 0}
    while True:
        f = dict(tuple(map(int, l.split(","))) for l in subprocess.check_output("nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits", shell=True, text=True).split("\n") if l)
        for g in ok:
            ok[g] = ok[g] + 1 if f[g] >= 24000 else 0
            if ok[g] >= 4: return g
        time.sleep(60)
say("QUEUED")
for mode in ("check20", "sample"):
    for m, (r, c) in M.items():
        d = O / f"{m}_{mode}"
        if (d / "predictions.parquet").exists(): continue
        for t in range(3):
            g = gpu(); say("START", m, mode, "GPU", g)
            with open(O / f"{m}_{mode}.log", "a") as f: rc = subprocess.run(["nice", "-n", "10", sys.executable, str(H / "eval_sample.py"), str(S / r), str(S / r / c), mode, str(d), f"cuda:{g}"], stdout=f, stderr=subprocess.STDOUT).returncode
            if rc == 0: say("DONE", m, mode); break
            say("RETRY", m, mode, "exit", rc); time.sleep(300)
        else: say("SAMPLE_HALT", m, mode); sys.exit(1)
rc = subprocess.run([sys.executable, "-W", "ignore", str(H / "score_sample.py"), str(O / "scores.json"), "2000", *[f"{m}={O}/{m}_sample/predictions.parquet" for m in M]]).returncode
say("SAMPLE_SCORED" if rc == 0 else "SAMPLE_HALT scoring")
