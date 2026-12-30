"""Fill ledger.jsonl once from the files that hold each result. After this, add lines with ledger.py; never edit by hand.

  python backfill.py          write ledger.jsonl (refuses if it exists)
  python backfill.py --check  re-read every source and compare with ledger.jsonl

Headline number: mean Pearson r between predicted and reported % narrowing, 17 segments, imaged segments only.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE, S = Path(__file__).parent, Path("/volume/DeepCoro/experiments/step3")
W = HERE.parent
TOOL = Path.home() / ".claude/skills/auto-research/scripts/ledger.py"
LEDGER = HERE / "ledger.jsonl"

points = json.loads((S / "r_icc_all_versions_v20/r_icc_summary.json").read_text())["imaged"]
v21 = json.loads((W / "jepa_v21_seg/results/test_read_v21.json").read_text())["models"]
paired = json.loads((HERE / "versions_vs_v19.json").read_text())  # made by versions_vs_v19.py

def epoch(name):
    d = json.loads((W / f"jepa_v22_rebuild/results/epoch_scores/{name}.json").read_text())["models"]
    m = d[name]["T2_r17_imaged"]
    return dict(val=f"{m['point']:.3f}", diff=fmt(m["minus_v19"])), d["v19"]["T2_r17_imaged"]["point"]


def fmt(d):
    return f"{d[0]:.3f} [{d[1]:.3f}, {d[2]:.3f}]"


def test(v):
    p, r, d = points[v]["mean17_r"], *paired[v].values()
    assert abs(p - r[0]) < 1e-4, (v, p, r)  # recomputed r equals the released r
    return dict(test=f"{p:.3f}", ci=f"{r[1]:.3f}-{r[2]:.3f}", n=3194, **({} if v == "v19" else dict(diff=fmt(d))))


def test21(k):
    m = v21[k]["T2_r17_imaged"]
    return dict(test=f"{m['point']:.3f}", ci=f"{m['ci'][0]:.3f}-{m['ci'][1]:.3f}", n=3194, diff=fmt(m["minus_v19"]))


OLD = "versions_vs_v19.json"
EP = "../jepa_v22_rebuild/results/epoch_scores"
KEYS = ("val", "test", "ci", "n", "diff")
ROWS = [
    dict(id="v4", idea="curated videos, frames at peak filling", kind="safe", status="go", plan="none (older than plans)",
         **test("v4"), why="first version well above both baselines", evidence=OLD),
    dict(id="v6", parent="v4", idea="squared-error loss on % narrowing", kind="safe", status="go", plan="none (older than plans)",
         **test("v6"), why="last clear gain in r: +.036", evidence=OLD),
    dict(id="v12", parent="v6", idea="FFR/iFR trained with narrowing", kind="safe", status="same", plan="none (older than plans)",
         **test("v12"), why="pressure .721, narrowing unchanged", evidence=OLD),
    dict(id="v13", parent="v6", idea="one model for narrowing, lesions, FFR (via v8, v9, v11)", kind="safe", status="go", plan="v13 rule in HANDOFF.md",
         **test("v13"), why="one model does everything", evidence=OLD),
    dict(id="crops", parent="v13", idea="does the zoomed-in second look matter?", kind="audit", status="go",
         why="without it distal r falls .465 to .318", evidence="/volume/DeepCoro/experiments/decision_tree/decision_tree.mmd crop-pass ablation 2026-11-29"),
    dict(id="v15", parent="v13", idea="post-stent and dominance outputs", kind="safe", status="go", plan="v15_prep/v15_prereg.md",
         **test("v15"), why="new outputs, narrowing slightly lower", evidence=OLD),
    dict(id="v16", parent="v15", idea="copy the average of 3 earlier models", kind="safe", status="go", plan="v16_prep/v16_prereg.md",
         **test("v16"), why="back to the v12-v13 level", evidence=OLD),
    dict(id="v17", parent="v16", idea="repair 15% missing branch labels", kind="safe", status="same", plan="v17_prep/v17_prereg.md",
         **test("v17"), why="no clear change", evidence=OLD),
    dict(id="v18", parent="v17", idea="left/right-aware attention", kind="safe", status="stop",
         why="validation not above v17, never tested", evidence="/volume/DeepCoro/experiments/decision_tree/decision_tree.mmd I26-I27"),
    dict(id="v19.2", parent="v16", idea="100% occluded output", kind="safe", status="go", live="yes", plan="v19_prep/v19_prereg.md",
         val=f"{epoch('V23_e4')[1]:.3f}", **test("v19"),
         why="occlusion AUPRC .384 to .461; in production", evidence=OLD),
    dict(id="v20", parent="v19.2", idea="copy the average of v16, v17, v19", kind="safe", status="same", plan="v20_prep/v20_prereg.md",
         **test("v20"), why="identical r", evidence=OLD),
    *[dict(id=i, parent="v19.2", idea=t, kind="safe", status="stop", plan="jepa_v21_seg/prereg_v21.md",
           **test21(k), why=w, evidence="../jepa_v21_seg/results/test_read_v21.json")
      for i, k, t, w in (("v21 masks", "NEW_lock", "new segmentation teacher", "r +.002 n.s., FFR AUROC -.048"),
                         ("v21 control", "CTL_lock", "same training, old masks", "r -.001 n.s."))],
    dict(id="readers", parent="v19.2", idea="how well do cardiologists agree with the report?", kind="audit", status="run",
         evidence="/volume/DeepCoro/experiments/step3/reader_study_v1/README.md 34 of 2,000 reads on 2026-12-22"),
    dict(id="v22", parent="v19.2", idea="rebuild from EchoJEPA with fresh heads", kind="wild", status="same", plan="jepa_v22_rebuild/prereg_v22.md",
         **epoch('V22_e3')[0], why="stopped after 4 epochs, continued as v23", evidence=f"{EP}/V22_e3.json"),
    dict(id="v23", parent="v22", idea="rebuild, 9 full passes over the data", kind="wild", status="run", plan="jepa_v23_fullpass/prereg_v23.md",
         **epoch('V23_e4')[0], evidence=f"{EP}/V23_e4.json (epoch 5 of 9)"),
    dict(id="v24", parent="v23", idea="new masks and decoder", kind="safe", status="plan", plan="jepa_v24_decoder/prereg_v24.md"),
    dict(id="v25", parent="v23", idea="videos chosen by the new view classifier", kind="safe", status="plan", plan="jepa_v25_diagbags/prereg_v25.md"),
    dict(id="control", parent="v23", idea="same training, nothing new", kind="safe", status="plan", plan="jepa_v25_diagbags/prereg_v25.md"),
]

if __name__ == "__main__":
    if "--check" in sys.argv:
        first, bad = {}, 0
        for line in LEDGER.read_text().splitlines():
            r = json.loads(line)
            first.setdefault(r["id"], r)
        for r in ROWS:
            for k in KEYS:
                if k in r and str(first[r["id"]].get(k)) != str(r[k]):
                    bad += 1
                    print("DIFFERS", r["id"], k, first[r["id"]].get(k), "source", r[k])
        print(f"{sum(k in r for r in ROWS for k in KEYS)} numbers compared with their source files, {bad} differ")
        sys.exit(bad > 0)
    if LEDGER.exists():
        sys.exit("ledger.jsonl exists; add lines with ledger.py")
    for r in ROWS:
        subprocess.run([sys.executable, TOOL, "add", LEDGER, *[f"{k}={v}" for k, v in r.items()]], check=True)
