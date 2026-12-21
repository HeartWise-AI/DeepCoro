"""Apply prereg_v21.md section 4 (release rule) to the one test read, as written, and print every target incl. losses.
NEW is releasable iff (a) at least one of the 7 score metrics improves vs v19.2 with paired 95% CI > 0, (b) T1 paired lower
bound > -.01, (c) no gate metric loses beyond per-model CI overlap. CTL and DESC get the same read-out (CTL is the control arm;
DESC is descriptive only). Interpretation stated here, before the result is read: the two composite items (CTO AUPRC, calcification
AUPRC = mean of macro and micro) have no paired CI of their own, so (a) is reported both ways: strict = both macro and micro CI > 0,
lenient = either. T1 is checked on the 18-segment macro AUROC (GOAL.md T1) and on the 17-segment version used by the gate.
Usage: release_v21.py results/test_read_v21.json results/release_v21.json"""
import json, sys

R = json.load(open(sys.argv[1])); M = R["models"]; ref = M["v19"]
ITEMS = {"stenosis imaged r": ["T2_r17_imaged"], "FFR AUROC": ["T3_ffr_auroc"], "FFR r": ["T3_ffr_r"], "iFR AUROC": ["T4_ifr_auroc"],
         "iFR r": ["T4_ifr_r"], "CTO AUPRC": ["cto_auprc_macro", "cto_auprc_micro"], "calcification AUPRC": ["calcif_auprc_macro", "calcif_auprc_micro"]}
GATE = ["T1_macro_auroc17", "T6_occluded_auroc", "T6_occluded_auprc", "thrombus_auprc_macro", "thrombus_auprc_micro"]
out = {"rule": __doc__, "n_studies": R["n_studies"], "n_patients": R["n_patients"], "n_bootstrap": R["n_bootstrap"], "models": {}}
for m in [k for k in M if k.endswith("_lock")]:
    up = {n: [k for k in ks if M[m][k]["minus_v19"][1] > 0] for n, ks in ITEMS.items()}
    a_strict = [n for n, ks in ITEMS.items() if len(up[n]) == len(ks)]; a_len = [n for n in ITEMS if up[n]]
    b = {k: M[m][k]["minus_v19"][1] for k in ("T1_macro_auroc18", "T1_macro_auroc17")}
    c = {k: M[m][k]["ci"][1] >= ref[k]["ci"][0] for k in GATE}
    ok = lambda a: bool(a) and all(v > -.01 for v in b.values()) and all(c.values())
    out["models"][m] = {"a_improved_strict": a_strict, "a_improved_lenient": a_len, "b_T1_lower": b, "c_gate_overlap": c,
                        "releasable_strict": ok(a_strict), "releasable_lenient": ok(a_len)}
    print(f"\n{m}: (a) strict {a_strict or 'none'} | lenient {a_len or 'none'}; (b) T1 lower {b}; (c) gate {'all overlap' if all(c.values()) else [k for k, v in c.items() if not v]}")
    print(f"  RELEASABLE: strict {out['models'][m]['releasable_strict']}, lenient {out['models'][m]['releasable_lenient']}")
    for k, v in M[m].items():
        if isinstance(v, dict) and "minus_v19" in v and not k.startswith("seg_"):
            d = v["minus_v19"]; f = "UP" if d[1] > 0 else ("DOWN" if d[2] < 0 else "")
            print(f"  {k:30s} v19 {ref[k]['point']}  v16 {M['v16'][k]['point'] if k in M['v16'] else '-'}  {m} {v['point']}  d {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}] {f}")
json.dump(out, open(sys.argv[2], "w"), indent=1)
