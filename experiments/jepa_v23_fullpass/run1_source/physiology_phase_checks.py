"""CPU terminal-supervision checks, including loss of the original launcher."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def main():
    runner=str(Path("physiology_phase_supervisor.py").resolve());passed=[]
    with tempfile.TemporaryDirectory(prefix="pressure-phase-check-") as folder:
        root=Path(folder)
        for name,code,timeout in [("success","print('synthetic success')",5),
                                  ("failure","raise SystemExit(7)",5),
                                  ("timeout","import time;time.sleep(10)",.2)]:
            spec=dict(command=[sys.executable,"-c",code],record=str(root/(name+".json")),log=str(root/(name+".log")),timeout_seconds=timeout)
            path=root/(name+"_spec.json");path.write_text(json.dumps(spec))
            p=subprocess.run([sys.executable,runner,"--spec",str(path)],timeout=15)
            result=json.load(open(spec["record"]))
            if name=="success":assert p.returncode==0 and result["exit_code"]==0 and result["status"]=="complete"
            elif name=="failure":assert p.returncode!=0 and result["exit_code"]==7 and result["status"]=="failed"
            else:assert p.returncode!=0 and result["timed_out"] and result["seconds"]<5
            passed.append(name)
        spec=dict(command=[sys.executable,"-c","import time;time.sleep(.5)"],record=str(root/"detached.json"),log=str(root/"detached.log"),timeout_seconds=5)
        path=root/"detached_spec.json";path.write_text(json.dumps(spec))
        launcher="import subprocess,sys;subprocess.Popen(sys.argv[1:],start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)"
        subprocess.run([sys.executable,"-c",launcher,sys.executable,runner,"--spec",str(path)],check=True)
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            if Path(spec["record"]).exists():
                result=json.load(open(spec["record"]))
                if result["status"]=="complete":break
            time.sleep(.05)
        else:raise AssertionError("Detached supervisor failed to commit terminal status")
        assert result["exit_code"]==0
        passed.append("Original launcher exits; detached supervisor still commits exact child exit0")
    result=dict(status="passed",passed=len(passed),checks=passed,gpu_used=False)
    Path("physiology_phase_checks.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))


if __name__=="__main__":main()
