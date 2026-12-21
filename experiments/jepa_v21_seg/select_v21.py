"""Prereg §3 selection (prereg_v21.md), applied exactly. Input: one score_v21.py JSON with v19 + every candidate epoch.
Gate vs v19.2 (all required): T1 stenosis macro AUROC (17 seg), T6 occluded AUROC and AUPRC, thrombus AUPRC macro and micro:
per-model 95% CIs overlap v19.2's or are higher (fail only if candidate CI upper < v19.2 CI lower).
Score among passing epochs: equal-weight mean of 7 items, z = paired delta / bootstrap SD of the delta:
T2 imaged r, FFR AUROC, FFR r, iFR AUROC, iFR r, CTO AUPRC (mean of z macro, z micro), calcification AUPRC (same).
Tie within .05 z -> higher imaged r. None passes -> stop, no test read."""
import json, sys, hashlib, numpy as np
from pathlib import Path
R = json.load(open(sys.argv[1])); out = sys.argv[2]; M = R["models"]; ref = M["v19"]
GATE = ["T1_macro_auroc17", "T6_occluded_auroc", "T6_occluded_auprc", "thrombus_auprc_macro", "thrombus_auprc_micro"]
ITEMS = {"stenosis imaged r": ["T2_r17_imaged"], "FFR AUROC": ["T3_ffr_auroc"], "FFR r": ["T3_ffr_r"], "iFR AUROC": ["T4_ifr_auroc"],
         "iFR r": ["T4_ifr_r"], "CTO AUPRC": ["cto_auprc_macro", "cto_auprc_micro"], "calcification AUPRC": ["calcif_auprc_macro", "calcif_auprc_micro"]}
z = lambda e: e["minus_v19"][0] / e["sd_minus_v19"]
arms = {}
for m in [k for k in M if k != "v19"]:
    arm = m.split("_e")[0]; g = {k: {"cand_ci": M[m][k]["ci"], "v19_ci": ref[k]["ci"], "pass": M[m][k]["ci"][1] >= ref[k]["ci"][0]} for k in GATE}
    it = {n: float(np.mean([z(M[m][k]) for k in ks])) for n, ks in ITEMS.items()}
    arms.setdefault(arm, []).append({"epoch": m, "gate": g, "gate_pass": all(v["pass"] for v in g.values()), "items_z": it,
                                     "score": float(np.mean(list(it.values()))), "imaged_r": M[m]["T2_r17_imaged"]["point"]})
sel = {}
for arm, c in arms.items():
    ok = sorted([x for x in c if x["gate_pass"]], key=lambda x: -x["score"])
    if not ok: sel[arm] = None; continue
    top = [x for x in ok if ok[0]["score"] - x["score"] <= .05]
    sel[arm] = max(top, key=lambda x: x["imaged_r"])["epoch"]
ckpt = {}
for arm, e in sel.items():
    if e:
        f = Path(f"/volume/DeepCoro/experiments/step3/integrated_v21_{arm}_run1/epoch_0{e.split('_e')[1]}.pt")
        ckpt[arm] = {"path": str(f), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
ev = {"rule": __doc__, "scores_file": sys.argv[1], "n_studies": R["n_studies"], "n_patients": R["n_patients"], "n_bootstrap": R["n_bootstrap"],
      "candidates": arms, "selected": sel, "locked_checkpoints": ckpt}
Path(out).write_text(json.dumps(ev, indent=1))
for arm, c in arms.items():
    for x in c: print(f"{x['epoch']:8s} gate {'PASS' if x['gate_pass'] else 'FAIL'} score {x['score']:+.3f} " + " ".join(f"{n}:{v:+.2f}" for n, v in x["items_z"].items()) + ("" if x["gate_pass"] else "  failed: " + ",".join(k for k, v in x["gate"].items() if not v["pass"])))
print("SELECTED", sel); print("LOCKED", {a: v["sha256"][:12] for a, v in ckpt.items()})
