"""Explicit runtime constructor guard around an unchanged frozen study CLI."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

from physiology_constructor_guard import guarded_load,source_sha


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--entrypoint",required=True);p.add_argument("--runtime-manifest",required=True)
    a,remaining=p.parse_known_args();entry=Path(a.entrypoint).resolve();runtime=json.loads(Path(a.runtime_manifest).read_text())
    import hashlib
    for path,expected in runtime["file_guards"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:raise ValueError("Frozen operational runtime changed")
    if entry.name!="physiology_strict_resumable.py" or not remaining or remaining[0] not in ("train","evaluate"):
        raise ValueError("Guard supports only the pinned strict full-bundle train/evaluate entrypoint")
    expected=runtime["model_entrypoint_sha256"]
    if hashlib.sha256(entry.read_bytes()).hexdigest()!=expected:raise ValueError("Frozen learning/inference source changed")
    module_name="physiology_strict_resumable"
    spec=importlib.util.spec_from_file_location(module_name,entry);module=importlib.util.module_from_spec(spec)
    sys.modules[module_name]=module;spec.loader.exec_module(module)
    original=module.load_integrated
    def explicitly_guarded_loader(*args,**kwargs):
        model,config,payload=guarded_load(original,*args,**kwargs)
        metadata=payload["lineage"]["runtime_checkpoint_constructor_guard"]
        metadata.update(operational_runtime_manifest=str(Path(a.runtime_manifest).resolve()),
                        operational_runtime_sha256=hashlib.sha256(Path(a.runtime_manifest).read_bytes()).hexdigest(),
                        guarded_entrypoint_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        unchanged_original_model_entrypoint_sha256=expected)
        return model,config,payload
    module.load_integrated=explicitly_guarded_loader
    sys.argv=[str(entry),*remaining]
    module.main()


if __name__=="__main__":main()
