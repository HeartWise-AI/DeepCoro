"""Rebuild the v23 run 1 source folder: python rebuild.py ECHOJEPA_CLONE OUTPUT_FOLDER"""
import hashlib, json, pathlib, subprocess, sys

COMMIT = "9b12361f3234fe557aa0466e2c9a0607531f93e0"
here, (clone, out) = pathlib.Path(__file__).resolve().parent, map(pathlib.Path, sys.argv[1:3])
files = json.loads((here / "snapshot_manifest.json").read_text())["files"]
for name, want in files.items():
    if name.startswith("echojepa/"):
        data = subprocess.run(["git", "-C", clone, "show", f"{COMMIT}:{name.removeprefix('echojepa/')}"], check=True, capture_output=True).stdout
    else:
        data = (here / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != want:
        sys.exit(f"{name} is not the file the run used")
    (out / name).parent.mkdir(parents=True, exist_ok=True)
    (out / name).write_bytes(data)
print(f"{len(files)} files rebuilt in {out}, all identical to the run")
