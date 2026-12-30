"""Parse OCR'd review reports into segment -> severity, decide AI vs human per report, attach rater answers."""
import json, re, sys
import numpy as np, pandas as pd
sys.path.insert(0, "../step1")
from baseline_clip import load_with_labels, SEGS

SEG_ALIASES = {"left main": "left_main", "prox lad": "prox_lad", "mid lad": "mid_lad", "dist lad": "dist_lad", "d1": "D1", "dl": "D1",
               "d2": "D2", "prox lcx": "prox_lcx", "mid lcx": "mid_lcx", "dist lcx": "dist_lcx", "om1": "om1", "oml": "om1", "om2": "om2",
               "prox rca": "prox_rca", "mid rca": "mid_rca", "dist rca": "dist_rca", "pda": "pda", "posterolateral": "posterolateral",
               "bx": "bx", "lvp": "lvp"}
BIN_MID = {"30-50": 40, "50-70": 60, "70-90": 80, ">=70": 75, ">=90": 95, "occluded": 100}


def bin_of(v):  # report template bins applied to a % stenosis value
    if v >= 100: return "occluded"
    if v >= 90: return ">=90"
    if v >= 70: return "70-90"
    if v >= 50: return "50-70"
    if v >= 30: return "30-50"
    return "<30"


def parse(text):
    """-> {segment: bin}; joins wrapped lines; fixes OCR of '≥' as '2' and 'l' for '1'."""
    t = re.sub(r"\n(?=calcification|thrombus)", " ", text.lower()); out = {}
    for line in t.splitlines():
        line = re.sub(r"^[^a-z0-9<>≥]+", "", line.strip()).replace("1lcx", "lcx").replace("≥", ">=")
        m = re.match(r"(occluded)\s+(.+?)(?:\s+with.*)?$", line) or re.match(r"(>=?\s*\d+|2[79]0|\d+-\d+|\d+)%\s+stenosis of the\s+(.+?)(?:\s+\(.*\))?(?:\s+with.*)?$", line)
        if not m: continue
        b, seg = m.group(1).replace(" ", ""), m.group(2).strip()
        b = {"270": ">=70", "290": ">=90", "70": ">=70", "90": ">=90"}.get(b, b)
        seg = SEG_ALIASES.get(re.sub(r"\s*\(.*", "", seg))
        if seg and (b in BIN_MID or b == "occluded"): out[seg] = b
    return out


def answers(x):
    res = []
    for proj in x["projects"].values():
        for lab in proj["labels"]:
            a = {"rater": lab["label_details"]["created_by"]}
            for c in lab["annotations"]["classifications"]:
                a[c["name"]] = c.get("radio_answer", {}).get("name") or c.get("text_answer", {}).get("content")
            res.append(a)
    return res


ocr = pd.read_parquet("reports_ocr.parquet")
clip = load_with_labels().drop_duplicates("StudyInstanceUID").set_index("StudyInstanceUID")
rows = []
for name in ("review_B_single", "review_A_ab"):
    for l in open(f"exports/{name}.ndjson"):
        x = json.loads(l); gk = x["data_row"]["global_key"]; uid = "2.16.124." + gk.replace("grid_", "")
        text = ocr[(ocr.project == name) & (ocr.global_key == gk)].text.iloc[0]
        parts = {"single": text} if name == "review_B_single" else dict(zip(["A", "B"], re.split(r"REPORT B", text, maxsplit=1) + [""]))
        for which, t in parts.items():
            rep = parse(t); normal = "no significant obstructive" in t.lower()
            if uid not in clip.index: continue
            c = clip.loc[uid]
            human = {s: bin_of(c[f"{s}_stenosis"]) for s in SEGS if pd.notna(c[f"{s}_stenosis"])}
            ai = {s: bin_of(c[f"{s}_stenosis_pred"]) for s in SEGS}
            score = lambda ref: np.mean([(rep.get(s, "<30") == ref.get(s, "<30")) or (rep.get(s) == ">=70" and ref.get(s) in ("70-90", ">=90", "occluded")) or (rep.get(s) == ">=90" and ref.get(s) in (">=90", "occluded")) for s in SEGS])
            rows.append(dict(project=name, which=which, uid=uid, n_findings=len(rep), normal=normal, report=json.dumps(rep),
                             match_human=score(human), match_ai=score(ai), answers=json.dumps(answers(x))))
df = pd.DataFrame(rows); df["source"] = np.where(df.match_human > df.match_ai, "human", np.where(df.match_ai > df.match_human, "AI", "tie"))
df.to_parquet("reports_parsed.parquet")
print(df.groupby(["project", "which", "source"]).size()); print(df[["match_human", "match_ai"]].describe().round(3))
