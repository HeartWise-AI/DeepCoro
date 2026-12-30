#!/usr/bin/env python3
"""Block DICOM files and patient-level or partner data from this public repository.

  python scripts/data_guard.py --staged            files about to be committed (used by .githooks/pre-commit)
  python scripts/data_guard.py --range BASE HEAD   every file version added by the commits in BASE..HEAD (used by CI)
  python scripts/data_guard.py --all               every file version in every commit of the current branch

--range reads every commit, not only the final state: a file that is added and then deleted stays in the history.
Messages never show file contents, and long numbers in file names are masked, because CI logs are public.
It cannot see patient-level data drawn in a figure outside a partner folder: people still have to look at figures.
"""
import argparse
import csv
import json
import re
import subprocess
import sys

MIN_VALUES = 20  # a list this long in a JSON file is treated as one value per case
MIN_ROWS = 20    # a table this long is treated as one row per case, whatever its columns are called
MIN_ID_ROWS = 2  # with an identifier column, a couple of rows are enough
MIN_ID_ROWS_DOC = 6  # in a document, so that a short made-up example of an input table is allowed
DICOM_EXT = (".dcm", ".dicom", ".dic", ".ima")
DATA_EXT = (".parquet", ".feather", ".xlsx", ".xls", ".pkl", ".pickle", ".npy", ".npz", ".h5", ".hdf5", ".mat", ".sav",
            ".rds", ".rdata", ".sqlite", ".db", ".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".avi", ".mp4", ".nii")
PARTNER = re.compile(r"(^|[/_.-])(stanford|fame|partner|external_validations?)", re.I)
PARTNER_OK = (".py", ".sh", ".md", ".diff", ".yml", ".yaml", ".toml")
ID_COLUMN = re.compile(r"^(case|case_?(id|no|number|code)|(patient|study|subject|record|exam)s?_?(id|uid|key|name|number)?|mrn|accession\w*|"
                       r"dob|(date_?of_?)?birth_?(date)?|(study|series|sop)_?instance_?uid|file_?name|dicom_?path)$", re.I)
UID = re.compile(r"(?<![\d.])[12](?:\.\d+){6,}(?![\d.])")
STANDARD_UID = "1.2.840.10008."  # DICOM's own registry (file and transfer types), not patient data


def git(*args, data=None):
    return subprocess.run(["git", *args], input=data, capture_output=True, check=True).stdout


def shown(path):
    return re.sub(r"\d[\d.]{5,}", "#", path)


def number_lists(node):
    """Lengths of the lists of numbers anywhere in a JSON document."""
    if isinstance(node, dict):
        for value in node.values():
            yield from number_lists(value)
    elif isinstance(node, list):
        yield sum(isinstance(x, (int, float)) and not isinstance(x, bool) for x in node)
        for value in node:
            yield from number_lists(value)


def id_keys(node):
    if isinstance(node, dict):
        yield from (k for k in node if ID_COLUMN.match(k.strip().replace(" ", "_")))
        for value in node.values():
            yield from id_keys(value)
    elif isinstance(node, list):
        for value in node:
            yield from id_keys(value)


def table_problem(rows, min_rows=MIN_ID_ROWS):
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        return None
    if any(ID_COLUMN.match(c.strip().replace(" ", "_")) for c in rows[0]) and len(rows) - 1 >= min_rows:
        return "table with a case or patient identifier column"
    return None


def problems(path, blob):
    """Reasons why this file must not be public (empty list: fine)."""
    low, found = path.lower(), []
    if low.endswith(DICOM_EXT) or blob[128:132] == b"DICM":
        found.append("DICOM file")
    if low.endswith(DATA_EXT):
        found.append("data, archive or video file: keep it on the NAS")
    if PARTNER.search(path) and not low.endswith(PARTNER_OK):
        found.append("results file or figure in a partner-data folder")
    if b"\0" in blob[:8192]:
        return found
    text = blob.decode("utf-8", "replace")
    if any(len(u) >= 30 and not u.startswith(STANDARD_UID) for u in UID.findall(text)):
        found.append("DICOM study or image identifier")
    if low.endswith((".json", ".jsonl", ".ndjson", ".ipynb")):
        try:
            docs = [json.loads(text)]
        except ValueError:
            try:
                docs = [json.loads(line) for line in text.splitlines() if line.strip()]
            except ValueError:
                docs = []
                found.append("JSON file that cannot be read")
        if max((n for d in docs for n in number_lists(d)), default=0) >= MIN_VALUES:
            found.append(f"JSON list of {MIN_VALUES} or more numbers, probably one per case")
        if sum(1 for d in docs for _ in id_keys(d)) >= MIN_ID_ROWS:
            found.append("JSON records with case or patient identifiers")
    if low.endswith((".csv", ".tsv", ".tab")):
        rows = list(csv.reader(text.splitlines(), delimiter="," if low.endswith(".csv") else "\t"))
        reason = table_problem(rows)
        if reason or len(rows) > MIN_ROWS:
            found.append(reason or f"table with {MIN_ROWS} or more rows, probably one per case")
    if low.endswith((".md", ".txt", ".html")):
        block = []
        for line in [*text.splitlines(), ""]:
            if line.lstrip().startswith("|"):
                block.append([c for c in line.strip().strip("|").split("|")])
            elif block:
                reason = table_problem([r for r in block if not all(re.fullmatch(r"[\s:-]*", c) for c in r)], MIN_ID_ROWS_DOC)
                if reason and reason not in found:
                    found.append(reason)
                block = []
    return found


def staged():
    for path in git("diff", "--cached", "--name-only", "-z", "--diff-filter=d").decode("utf-8", "replace").split("\0"):
        if path:
            yield "staged", path, git("show", f":{path}")


def in_commits(revs):
    seen = set()
    for commit in git("rev-list", "--reverse", *revs).decode().split():
        # -m: compare a merge with each parent, so data added while merging is seen too
        out = git("diff-tree", "-r", "-m", "--root", "--no-commit-id", "--no-renames", "--diff-filter=d", "-z", commit)
        parts = out.decode("utf-8", "replace").split("\0")
        for meta, path in zip(parts[::2], parts[1::2]):
            mode, blob = meta.split()[1], meta.split()[3]
            if mode != "160000" and (blob, path) not in seen:
                seen.add((blob, path))
                yield commit[:10], path, git("cat-file", "blob", blob)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--staged", action="store_true")
    mode.add_argument("--range", nargs=2, metavar=("BASE", "HEAD"))
    mode.add_argument("--all", action="store_true")
    a = ap.parse_args(argv)
    files = staged() if a.staged else in_commits([f"{a.range[0]}..{a.range[1]}"] if a.range else ["HEAD"])
    checked = bad = 0
    for where, path, blob in files:
        checked += 1
        for reason in problems(path, blob):
            bad += 1
            print(f"BLOCKED {where} {shown(path)}: {reason}")
    print(f"data guard: {checked} file versions checked, {bad} problem(s)")
    if bad:
        print("This repository is public. Keep patient-level, partner and DICOM data on the NAS and commit summary results only.\n"
              "Deleting the file in a new commit is not enough: remove it from the commit that added it, before pushing.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
