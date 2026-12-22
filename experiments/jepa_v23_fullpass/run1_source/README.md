# Code of DeepCORO v23, run 1

The exact code the v23 full-pass training runs, copied from its snapshot folder on the training server
(`experiments/step3/integrated_v23_run1/source`). It is a record of that run, not a library: change the modules in
`experiments/step3`, not here.

- 127 Python files are here. 26 of them are also elsewhere in this repository with the same content.
- The other 49 files (folder `echojepa/`) are exact copies from
  [EchoJEPA](https://github.com/HeartWise-AI/EchoJEPA) at commit `9b12361f3234fe557aa0466e2c9a0607531f93e0`, so they are not repeated.
- `snapshot_manifest.json` was written when the run started. It holds the SHA-256 of all 176 files.
- `rebuild.py` puts the full snapshot together again and checks every file against the manifest:

```bash
git clone https://github.com/HeartWise-AI/EchoJEPA.git /tmp/EchoJEPA
python rebuild.py /tmp/EchoJEPA /tmp/v23_source
```

The run was started with `../launch_v23.sh`; the plan and the stopping rules are in `../prereg_v23.md`. Data, weights
and predictions are not in git.
