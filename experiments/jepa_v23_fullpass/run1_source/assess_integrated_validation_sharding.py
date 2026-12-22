"""Document the immutable live consumer's support for external validation parts."""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path

from experiment_protocol import write_json_atomic
from integrated_data import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run, out = Path(args.run).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out/"assessment.json").exists():
        raise FileExistsError("A completed source assessment is immutable; choose a new version")
    config = json.loads((run/"run_config.json").read_text())
    source = run/"source"/"train_integrated_resumable.py"
    text = source.read_text()
    tree = ast.parse(text)
    functions = {n.name:n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    validation = functions["resumable_validation"]
    reads = [n for n in ast.walk(validation) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "read_validation_parts"]
    loops = [n for n in validation.body if isinstance(n, ast.For)]
    if len(reads) != 1 or len(loops) != 1 or reads[0].lineno >= loops[0].lineno:
        raise ValueError("The consumer changed; repeat the assessment instead of applying this conclusion")
    pointer = json.loads((run/"resume_state.json").read_text())
    preserved = None
    # Preserve the initial committed parameter bytes for any later independent
    # parity experiment. AtomicTrainingState replaces slots, never writes
    # their inode in-place, so a hard link does not mutate or pin a live slot.
    if pointer["sequence"] == 0 and pointer["next_study"] == 0:
        path = run/pointer["file"]
        if sha256_file(path) != pointer["sha256"]:
            raise ValueError("Initial committed state bytes changed")
        target = out/"initial_committed_state.pt"
        if not target.exists():
            os.link(path, target)
        if sha256_file(target) != pointer["sha256"]:
            raise ValueError("Preserved initial state differs from the committed bytes")
        preserved = {"path": str(target), "sha256": pointer["sha256"], "copy_method": "hard link to immutable atomic-replace inode"}
    result = {"state": "assessed", "supported_for_live_concurrent_replicas": False,
              "source_snapshot_sha256": config["source_snapshot_sha256"], "consumer_file_sha256": sha256_file(source),
              "consumer_path": str(source), "single_part_scan_line": reads[0].lineno, "remaining_study_loop_line": loops[0].lineno,
              "reason": "Parts are scanned once before the loader; every remaining study is then computed unconditionally. The live writer does not honor external per-part locks or recheck completed parts.",
              "additional_constraint": "The reader rejects noncontiguous pre-existing chunks, so out-of-order commits can abort entry. The checkpoint becomes available immediately before validation, after which the consumer has already committed to its remaining studies.",
              "supported_scope": "Precomputed contiguous prefix present before validation entry, or explicit recovery after the original worker is terminal; not concurrent substitution during an active epoch validation.",
              "decision": "Keep sequential full validation unchanged. No replica GPU parity or long coordinator is launched because results cannot safely shorten this live consumer.",
              "model_or_data_protocol_changed": False, "live_source_modified": False, "trainer_interrupted": False,
              "future_protocol_needed": "A coordinated per-chunk lease and a recheck before each forward, or an explicit external-validation barrier followed by strict full-coverage merge; same checkpoint bytes/bf16/preprocessing/bags and no averaging.",
              "cpu_contract_tests": ["out-of-order replica chunk rejected", "valid chunk arriving after entry still computed and overwritten"],
              "preserved_initial_state": preserved, "training_process": json.loads((run/"process.json").read_text()),
              "finalization_process": json.loads((run/"finalization_observer"/"process.json").read_text())}
    write_json_atomic(out/"assessment.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
