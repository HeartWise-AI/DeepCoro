"""Wait for an authentic pressure-report exit before regression-prior audit."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--spec",required=True);a=p.parse_args()
    spec=json.loads(Path(a.spec).read_text());phase=Path(spec["required_phase"])
    if sha(phase/"spec.json")!=spec["required_phase_spec_sha256"]:raise ValueError("Pressure report phase binding changed")
    expected=json.loads((phase/"spec.json").read_text())["command"]
    while True:
        terminal=phase/"terminal.json"
        if terminal.exists():
            receipt=json.loads(terminal.read_text())
            if receipt["command"]!=expected:raise ValueError("Terminal receipt belongs to another pressure report command")
            if receipt["status"]=="failed":raise RuntimeError("Pressure reporting failed; no continuous held-out audit was run")
            if receipt["status"]=="complete":
                if receipt["exit_code"]!=0 or receipt["timed_out"] or receipt["signal"] is not None:
                    raise RuntimeError("Pressure reporting did not genuinely succeed")
                break
        time.sleep(15)
    for name,expected_sha in spec["file_guards"].items():
        if sha(name)!=expected_sha:raise ValueError("Frozen continuous audit implementation changed")
    subprocess.run(spec["command"],check=True)


if __name__=="__main__":main()
