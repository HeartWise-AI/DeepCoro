"""fit_release.py run on the v19.2 outputs must give the files that are live now. Usage: check_release.py FIT.json"""
import json, sys, numpy as np
r = json.load(open(sys.argv[1])); J = "/volume/wt/pab-jepa-two-mask/inference-models/DeepCORO-JEPA/data/"; T = json.load(open("/media/data1/models/DeepCoro_Integrated/v19/thresholds.json"))["thresholds"]; bad = []
for k, v in r["thresholds"].items():
    if v != T[k]: bad.append((k, v, T[k]))
import subprocess; g = lambda f: json.loads(subprocess.check_output(["git", "-C", J, "show", f"2c0b236:inference-models/DeepCORO-JEPA/data/{f}"]))
d, s, c = g("stenosis_display.json"), g("severe_display_thresholds.json")["segments"], g("severe_chance_calibration.json"); bad += [("display", r["display"]["T0"], r["display"]["knots"])] if [r["display"]["T0"], *r["display"]["knots"], 100] != d["knots"]["estimate_pct"] else []
for k in s:
    a, b = r["severe"][k]["severe_threshold"], s[k]["severe_threshold"]
    if (a is None) != (b is None) or (a is not None and abs(a - b) > 1e-8) or r["severe"][k]["cross_fitted"] != s[k].get("cross_fitted"): bad.append(("severe", k, r["severe"][k], s[k]))
    if r["chance"][k]["knots"] != c["segments"][k]["knots"]: bad.append(("chance", k))
if r["stent"]["threshold"] != .0891: bad.append(("stent", r["stent"]))
print("compared", len(r["thresholds"]), "thresholds,", len(s), "severe cuts,", len(s), "chance curves, display, stent. Differences:", len(bad)); [print(str(b)[:300]) for b in bad[:12]]
