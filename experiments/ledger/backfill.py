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
v19v20 = json.loads((S / "v20_prep/release_rule_v20.json").read_text())["C_everything_else_kept"]["imaged_mean_r"]
v21 = json.loads((W / "jepa_v21_seg/results/test_read_v21.json").read_text())["models"]
early = json.loads((HERE / "early_intervals.json").read_text())  # v4, v6, v12: bootstrap of saved test predictions
dossier = {}
for line in Path("/media/data1/models/DeepCORO_JEPA/v19/performance/comparison.md").read_text().splitlines():
    if line.startswith("| Test |"):
        head = [c.strip(" *").split(" ")[0] for c in line.strip("|").split("|")]
    if line.startswith("| Mean r, imaged cells"):
        for h, c in zip(head, line.strip("|").split("|")):
            if "[" in c:
                dossier[h] = [float(x) for x in c.split("[")[1].split("]")[0].split(",")]


def epoch(name):
    d = json.loads((W / f"jepa_v22_rebuild/results/epoch_scores/{name}.json").read_text())["models"]
    return d[name]["T2_r17_imaged"]["point"], d["v19"]["T2_r17_imaged"]["point"]


def test(key, ci):
    return dict(test=f"{key:.3f}", ci=f"{ci[0]:.3f}-{ci[1]:.3f}", n=3194)


v23 = [epoch(f"V23_e{e}")[0] for e in range(5)]
OLD, REL = "r_icc_all_versions_v20/r_icc_summary.json", "v19/performance/comparison.md"
ROWS = [
    dict(id="v4", idea="curated videos, frames at peak filling", kind="safe", status="go", plan="none (older than plans)",
         **test(points["v4"]["mean17_r"], early["v4"][1]), why="first version well above both baselines", evidence=OLD),
    dict(id="v6", parent="v4", idea="squared-error loss on % narrowing", kind="safe", status="go", plan="none (older than plans)",
         **test(points["v6"]["mean17_r"], early["v6"][1]), why="last clear gain: +.036", evidence=OLD),
    dict(id="v12", parent="v6", idea="FFR/iFR trained with narrowing", kind="safe", status="same", plan="none (older than plans)",
         **test(points["v12"]["mean17_r"], early["v12"][1]), why="pressure .721, narrowing unchanged", evidence=OLD),
    dict(id="v13", parent="v6", idea="one model for narrowing, lesions, FFR (via v8, v9, v11)", kind="safe", status="go", plan="v13 rule in HANDOFF.md",
         **test(points["v13"]["mean17_r"], dossier["v13"]), why="one model does everything", evidence=REL),
    dict(id="crops", parent="v13", idea="does the zoomed-in second look matter?", kind="audit", status="go",
         why="without it distal r falls .465 to .318", evidence="decision_tree.mmd, crop-pass ablation 2026-11-29"),
    dict(id="v15", parent="v13", idea="post-stent and dominance outputs", kind="safe", status="go", plan="v15_prep/v15_prereg.md",
         **test(points["v15"]["mean17_r"], dossier["v15"]), why="new outputs, narrowing slightly lower", evidence=REL),
    dict(id="v16", parent="v15", idea="copy the average of 3 earlier models", kind="safe", status="go", plan="v16_prep/v16_prereg.md",
         **test(points["v16"]["mean17_r"], dossier["v16"]), why="back to the v12-v13 level", evidence=REL),
    dict(id="v17", parent="v16", idea="repair 15% missing branch labels", kind="safe", status="same", plan="v17_prep/v17_prereg.md",
         **test(points["v17"]["mean17_r"], dossier["v17"]), why="no clear change", evidence=REL),
    dict(id="v18", parent="v17", idea="left/right-aware attention", kind="safe", status="stop",
         why="validation not above v17, never tested", evidence="decision_tree.mmd I26-I27"),
    dict(id="v19.2", parent="v16", idea="100% occluded output", kind="safe", status="go", plan="v19_prep/v19_prereg.md",
         val=f"{epoch('V23_e4')[1]:.3f}", **test(points["v19"]["mean17_r"], dossier["v19"]),
         why="occlusion AUPRC .384 to .461; in production", evidence=REL),
    dict(id="v20", parent="v19.2", idea="copy the average of v16, v17, v19", kind="safe", status="same", plan="v20_prep/v20_prereg.md",
         **test(points["v20"]["mean17_r"], v19v20["v20"][1]), why="identical r", evidence="v20_prep/release_rule_v20.json"),
    *[dict(id=i, parent="v19.2", idea=t, kind="safe", status="stop", plan="jepa_v21_seg/prereg_v21.md",
           **test(v21[k]["T2_r17_imaged"]["point"], v21[k]["T2_r17_imaged"]["ci"]), why=w, evidence="jepa_v21_seg/results/test_read_v21.json")
      for i, k, t, w in (("v21 masks", "NEW_lock", "new segmentation teacher", "r +.002 n.s., FFR AUROC -.048"),
                         ("v21 control", "CTL_lock", "same training, old masks", "r -.001 n.s."))],
    dict(id="readers", parent="v19.2", idea="how well do cardiologists agree with the report?", kind="audit", status="run",
         evidence="Labelbox export 2026-12-22: 34 of 2,000 planned reads"),
    dict(id="v22", parent="v19.2", idea="rebuild from EchoJEPA with fresh heads", kind="wild", status="same", plan="jepa_v22_rebuild/prereg_v22.md",
         val=f"{epoch('V22_e3')[0]:.3f}", why="stopped after 4 epochs, continued as v23", evidence="epoch_scores/V22_e3.json"),
    dict(id="v23", parent="v22", idea="rebuild, 9 full passes over the data", kind="wild", status="run", plan="jepa_v23_fullpass/prereg_v23.md",
         val=f"{v23[-1]:.3f}", evidence="epoch_scores/V23_e4.json (epoch 5 of 9)"),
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
            for k in ("val", "test", "ci", "n"):
                if k in r and str(first[r["id"]].get(k)) != str(r[k]):
                    bad += 1
                    print("DIFFERS", r["id"], k, first[r["id"]].get(k), "source", r[k])
        print(f"{sum(k in r for r in ROWS for k in ('val', 'test', 'ci', 'n'))} numbers compared with their source files, {bad} differ")
        sys.exit(bad > 0)
    if LEDGER.exists():
        sys.exit("ledger.jsonl exists; add lines with ledger.py")
    for r in ROWS:
        subprocess.run([sys.executable, TOOL, "add", LEDGER, *[f"{k}={v}" for k, v in r.items()]], check=True)
