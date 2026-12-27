"""All values here are made up. Identifiers are built at run time so that this file passes the check itself."""
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "data_guard.py"
spec = importlib.util.spec_from_file_location("data_guard", SCRIPT)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)

DICOM = b"\0" * 128 + b"DICM" + b"\0" * 32
MADE_UP_UID = ".".join(["1", "2", "3"] + ["4567"] * 7)


@pytest.mark.parametrize("path, blob", [
    ("a/scan.dcm", b"x"),
    ("a/no_extension", DICOM),
    ("a/renamed.txt", DICOM),
    ("a/table.parquet", b"PAR1"),
    ("a/stanford_x/plot.png", b"\x89PNG"),
    ("a/fame_x.pdf", b"%PDF"),
    ("a/r.json", json.dumps({"m": {"pred": list(range(50))}}).encode()),
    ("a/r.json", json.dumps([{"case": "a", "v": 1}, {"case": "b", "v": 2}]).encode()),
    ("a/r.jsonl", b'{"patient_id": 1}\n{"patient_id": 2}\n'),
    ("a/r.csv", b"study_id,v\na,1\nb,2\n"),
    ("a/r.csv", b"x,v\n" + b"1,2\n" * 30),
    ("a/r.md", b"| Case | v |\n|---|---|\n" + b"| a | 1 |\n" * 10),
    ("a/run.log", f"loaded {MADE_UP_UID}".encode()),
])
def test_blocks(path, blob):
    assert guard.problems(path, blob)


@pytest.mark.parametrize("path, blob", [
    ("a/r.json", json.dumps({"r": 0.5, "ci": [0.4, 0.6], "n": 50}).encode()),
    ("a/r.csv", b"model,auroc\nA,0.8\nB,0.7\n"),
    ("a/stanford_x/summary.md", b"| Model | r |\n|---|---|\n| A | 0.5 |\n| B | 0.6 |\n"),
    ("README.md", b"| dicom_path | x |\n|---|---|\n| a | 1 |\n| b | 2 |\n"),
    ("a/stanford_x/run.py", b"print('ok')\n"),
    ("a/fig.png", b"\x89PNG\r\n\0\0"),
    ("a/x.py", b"XA = '1.2.840.10008.5.1.4.1.1.12.1.1.1.1.1'\n"),
])
def test_allows(path, blob):
    assert guard.problems(path, blob) == []


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for k in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(k)
    monkeypatch.chdir(tmp_path)

    def git(*args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                              check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q", "-b", "main")
    Path("README.md").write_text("hello\n")
    git("add", "."), git("commit", "-qm", "start")
    return git


def test_file_added_then_deleted_is_still_found(repo, capsys):
    base = repo("rev-parse", "HEAD")
    Path("1.2.34567.891011.dcm").write_bytes(DICOM)
    repo("add", "."), repo("commit", "-qm", "add")
    repo("rm", "-q", "1.2.34567.891011.dcm"), repo("commit", "-qm", "delete")
    assert guard.main(["--range", base, "HEAD"]) == 1
    assert "891011" not in capsys.readouterr().out


def test_staged_file_is_blocked_and_clean_one_passes(repo):
    Path("ok.md").write_text("fine\n")
    repo("add", ".")
    assert guard.main(["--staged"]) == 0
    Path("x.dcm").write_bytes(DICOM)
    repo("add", ".")
    assert guard.main(["--staged"]) == 1


def test_data_added_inside_a_merge_is_found(repo):
    base = repo("rev-parse", "HEAD")
    repo("switch", "-qc", "side")
    Path("a.md").write_text("a\n")
    repo("add", "."), repo("commit", "-qm", "a")
    repo("switch", "-q", "main")
    Path("b.md").write_text("b\n")
    repo("add", "."), repo("commit", "-qm", "b")
    repo("merge", "-q", "--no-commit", "--no-ff", "side")
    Path("x.dcm").write_bytes(DICOM)
    repo("add", "."), repo("commit", "-qm", "merge")
    assert guard.main(["--range", base, "HEAD"]) == 1
