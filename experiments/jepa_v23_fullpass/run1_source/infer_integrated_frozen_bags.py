"""Label-free, resumable inference on a fixed literal raw-video bag manifest.

prepare freezes validation-only rules and future input coverage without loading
any model or clinical outcomes. lock-selection is a separate validation-only
step after every candidate epoch is complete. predict needs that concrete lock.
No test prediction, checkpoint selection, or model training runs implicitly.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

GROUPS = ("prox_rca", "mid_rca", "dist_rca", "pda", "posterolateral", "left_main", "prox_lad", "mid_lad",
          "dist_lad", "D1", "D2", "prox_lcx", "mid_lcx", "dist_lcx", "om1", "om2", "bx", "lvp")
DISTAL = ("dist_lad", "dist_lcx", "pda", "posterolateral")
RAW_BASELINE_BAGS_SHA256 = "237fe6b6bf598ff18ed046e203beb476af08a46e32caa78ca0309ef538e35277"
RAW_BASELINE_ORDERED_HASH = "99f715ae7a8d0892afda5a7005661b0769475a633a4055e5acc7ec0c9ecf86ed"
_RUNTIME = None
_RUNTIME_SOURCE = None


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name+".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")
    temporary.replace(path)


def read_bags(path, expected_sha=None, expected_studies=None):
    path = Path(path)
    if expected_sha and sha(path) != expected_sha:
        raise ValueError("Frozen raw bag bytes changed")
    payload = json.loads(path.read_text())
    if payload.get("state") not in ("frozen", "complete"):
        raise ValueError("Raw input bags are not frozen/complete")
    cases, seen, seen_files = payload["studies"], set(), set()
    for case in cases:
        uid, files = str(case["StudyInstanceUID"]), case["FileNames"]
        if uid in seen or not files or files != sorted(set(files)) or len(files) > 12:
            raise ValueError("Frozen bags contain duplicates/empty inputs or differ from filename-sort cap12")
        if seen_files.intersection(files):
            raise ValueError("A frozen video is assigned to multiple studies")
        seen.add(uid)
        seen_files.update(files)
    if expected_studies is not None and len(cases) != expected_studies:
        raise ValueError("Fixed study coverage changed; never infer on a silently reduced cohort")
    return payload, cases


# v18 (v18_prep/v18_prereg.md section 2A; added 2026-11-18, default off). A producer trained with a side-dependent option
# (side_gating / visibility / negative mask) needs each video's run side at inference, from the same main_structure_name
# source as training (run_config training.side_source); without it every side is "unknown" and gating is silently off.
# For every other producer these helpers return None / {} and the frozen path is unchanged (no protocol key, the
# measured_forward call has no sides argument, no extra prediction or audit columns).
V18_SIDE_OPTIONS = ("side_gating", "visibility_weight", "negative_mask_weight")


def side_input_spec(config):
    """prepare: the side input bound into protocol["forward"] for a side-dependent producer, else None."""
    training = config["training"]
    if not any(training.get(k) for k in V18_SIDE_OPTIONS):
        return None
    source = Path(training.get("side_source") or "/media/data1/datasets/DeepCoro/2b_CathReport_HEMO_MHI_MERGED_2017-2024_VIDEO_LEVEL_with_status_and_split.parquet")
    return {"source": str(source), "source_sha256": sha(source), "column": "main_structure_name",
            "codes": {"Left Coronary": 0, "Right Coronary": 1, "otherwise": -1}}


def side_lookup_for_model(model, protocol):
    """predict / smoke: FileName -> side for a v18 model (protocol side input required and re-hashed), None otherwise."""
    v18 = bool(getattr(model, "v18_active", lambda: False)())
    spec = protocol["forward"].get("side_input")
    if not v18:
        if spec:
            raise ValueError("The protocol binds a per-video side input but the selected model has no side-dependent option")
        return None
    if not spec:
        raise ValueError("Side-dependent (v18) model but the protocol binds no per-video side input; gating would silently be off")
    if sha(spec["source"]) != spec["source_sha256"]:
        raise ValueError("Per-video side source bytes changed since prepare")
    from integrated_data import load_side_lookup  # the producer's own runtime (activate_runtime put it first on sys.path)
    return load_side_lookup(spec["source"])


def study_forward(runtime, model, clips, model_args, files, side_lookup):
    """One study through the frozen runtime; sides only when side_lookup is given (v18)."""
    if side_lookup is None:
        return runtime.measured_forward(model, clips, model_args), None  # the pre-v18 call, unchanged
    sides = [int(side_lookup.get(str(f), -1)) for f in files]
    return runtime.measured_forward(model, clips, model_args, sides=sides), sides


def v18_prediction_columns(result, groups):
    """{g}_visibility (probability) and {g}_imaged (1 = an allowed run exists) when the model returns them, else {}."""
    out = {}
    if "visibility_probability" in result:
        out.update({f"{g}_visibility": float(x) for g, x in zip(groups, result["visibility_probability"].float().cpu().tolist())})
    if "segment_imaged" in result:
        out.update({f"{g}_imaged": float(x) for g, x in zip(groups, result["segment_imaged"].float().cpu().tolist())})
    return out


def v19_prediction_columns(result, groups):
    """{g}_occluded_logit and {g}_occluded (probability) when the model has the v19 occluded head, else {}."""
    if "occluded_probability" not in result:
        return {}
    out = {f"{g}_occluded_logit": float(x) for g, x in zip(groups, result["occluded_logits"].float().cpu().tolist())}
    out.update({f"{g}_occluded": float(x) for g, x in zip(groups, result["occluded_probability"].float().cpu().tolist())})
    return out


def prepare(args):
    run, out = Path(args.run).resolve(), Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out/"protocol.json").exists():
        raise FileExistsError("A prepared selection/input protocol is immutable; choose a new version")
    config = json.loads((run/"run_config.json").read_text())
    bags_path = Path(args.bags).resolve()
    if args.bags_kind == "raw":
        payload, cases = read_bags(bags_path, expected_sha=RAW_BASELINE_BAGS_SHA256, expected_studies=3321)
        if payload["study_video_sets_sha256"] != RAW_BASELINE_ORDERED_HASH:
            raise ValueError("Input protocol is not the exact matched raw baseline bag version")
    else:  # curated: same studies, only diagnostic L/R coronary videos with contrast and no stent
        payload, cases = read_bags(bags_path, expected_studies=3321)
        if not payload.get("curated_input_protocol") or payload["study_video_sets_sha256"] != digest(cases):
            raise ValueError("Curated bags are not a self-consistent curated input protocol")
    if payload["canonical_cohort_sha256"] != config["canonical_cohort_sha256"]:
        raise ValueError("Raw baseline bags and model canonical cohort differ")
    cohort_path = Path(config["cohort_manifest"])
    if sha(cohort_path) != config["canonical_cohort_sha256"]:
        raise ValueError("Canonical cohort bytes changed")
    # This audit counts eligibility only; it never filters model input cases
    # or reads test outcome columns.
    cohort = pd.read_parquet(cohort_path, columns=["StudyInstanceUID", "eligible_corrected_test"]).set_index("StudyInstanceUID")
    eligible = cohort.reindex([c["StudyInstanceUID"] for c in cases]).eligible_corrected_test
    if eligible.isna().any():
        raise ValueError("A fixed raw baseline study is absent from the identity audit")
    metadata_path = Path(payload["source_metadata"])
    if sha(metadata_path) != payload["source_metadata_sha256"]:
        raise ValueError("Authoritative raw input metadata bytes changed")
    metadata = pd.read_parquet(metadata_path, columns=["FileName", "StudyInstanceUID", "status"]+(["main_structure_name", "contrast_agent_class", "stent_presence_class"] if args.bags_kind == "curated" else []))
    ambiguous = set(metadata.groupby("FileName").StudyInstanceUID.nunique().loc[lambda x:x > 1].index)
    authoritative = metadata.drop_duplicates("FileName").set_index("FileName")
    for case in cases:
        selected_files = authoritative.reindex(case["FileNames"])
        if set(case["FileNames"]) & ambiguous or not selected_files.status.eq("diagnostic").all() or not selected_files.StudyInstanceUID.eq(case["StudyInstanceUID"]).all():
            raise ValueError("A literal raw bag contains an unverified diagnostic status/study assignment")
        if args.bags_kind == "curated" and not (selected_files.main_structure_name.isin(["Left Coronary", "Right Coronary"])
                                                & selected_files.contrast_agent_class.eq(1) & selected_files.stent_presence_class.eq(0)).all():
            raise ValueError("A curated bag contains a non-coronary, non-contrast or stented video")
    val_bags = Path(config["readability_root"])/"val_bags.json"
    _, validation_cases = read_bags(val_bags, expected_studies=4647)
    source = run/"source"
    if sha(source/"snapshot_manifest.json") != config["source_snapshot_sha256"]:
        raise ValueError("Producer model source snapshot changed")
    for relative, expected in json.loads((source/"snapshot_manifest.json").read_text())["files"].items():
        if sha(source/relative) != expected:
            raise ValueError("Producer runtime module bytes changed")
    entry = out/"source"/Path(__file__).name
    entry.parent.mkdir(exist_ok=True)
    shutil.copy2(__file__, entry)
    protocol = {"state": "prepared_not_selected_not_inferred", "schema": "deepcoro.fixed_bag_evaluation.v1",
                "producer_run": str(run), "producer_run_config_sha256": sha(run/"run_config.json"),
                "producer_source": str(source), "producer_source_sha256": config["source_snapshot_sha256"],
                "entrypoint": str(entry), "entrypoint_sha256": sha(entry), "groups": list(GROUPS),
                "experiment_role": "stenosis_control", "combined_pressure_stenosis_goal_eligible": False,
                "canonical_cohort_sha256": config["canonical_cohort_sha256"],
                "authoritative_metadata_sha256": payload["source_metadata_sha256"], "source_selection_columns": ["FileName", "StudyInstanceUID", "status"]+(["main_structure_name", "contrast_agent_class", "stent_presence_class"] if args.bags_kind == "curated" else []), "bags_kind": args.bags_kind,
                "raw_bags": str(bags_path), "raw_bags_sha256": sha(bags_path),
                "ordered_study_video_bags_sha256": digest([{k:c[k] for k in ("StudyInstanceUID", "FileNames")} for c in cases]),
                "fixed_pre_exclusion_studies": len(cases), "fixed_input_videos": sum(len(c["FileNames"]) for c in cases),
                "corrected_eligible_studies_for_posthoc_comparison": int(eligible.sum()),
                "ineligible_studies_retained_for_prediction": int((~eligible).sum()),
                "input_protocol": payload.get("model_protocol", payload.get("input_protocol")),
                "validation_bags": str(val_bags), "validation_bags_sha256": sha(val_bags), "validation_studies": len(validation_cases),
                "selection": {"candidate_epochs": list(range(int(config["training"]["epochs"]))), "primary": "arithmetic mean of all four finite raw-validation severity Pearson r values",
                              "segments": list(DISTAL), "tie_break": "earliest epoch", "test_used": False,
                              "report_secondary": "all18macro AUROC, all18r, eachdistalr; LM threshold50, others70",
                              "macro_AUROC_goal": "paired canonical patient-bootstrap noninferiority margin-.02; reported gate, no test-based reselection"},
                "forward": {**{k:int(config["training"][k]) for k in ("full_res", "crop_res", "max_views", "crops_per_group")}, "frame_sampling": config["training"].get("frame_sampling", "uniform16"),
                            "precision": "frozen producer amp: CUDA bfloat16 with float32 outputs", "max_actual_encoder_calls": 2},
                "runtime_budget": {"GPU_memory_cap_gib": args.memory_gb, "prediction_wall_limit_seconds": args.wall_seconds,
                                   "estimated_model_hours": sum(len(c["FileNames"]) for c in cases)*args.seconds_per_video/3600,
                                   "planned_bound": f"up to {args.wall_seconds/3600:g} hours including raw I/O; per-study commits retained on timeout, no cohort reduction"},
                "clinical_outcome_columns_read": False, "test_predictions_run": False,
                "pressure_rule": "a final combined candidate must contain pressure and all18stenosis heads in one trained checkpoint; separate controls are not combined by averaging or head transplantation",
                "target_gates_claimed": False}
    side_input = side_input_spec(config)  # v18 only; None leaves the protocol exactly as before
    if side_input is not None:
        protocol["forward"]["side_input"] = side_input
    protocol["protocol_sha256"] = digest(protocol)
    atomic_json(out/"protocol.json", protocol)
    print(json.dumps({k:protocol[k] for k in ("state", "protocol_sha256", "fixed_pre_exclusion_studies", "fixed_input_videos", "corrected_eligible_studies_for_posthoc_comparison", "ineligible_studies_retained_for_prediction", "runtime_budget")}, indent=2), flush=True)


def read_protocol(path):
    protocol = json.loads(Path(path).read_text())
    if digest({k:v for k,v in protocol.items() if k != "protocol_sha256"}) != protocol["protocol_sha256"]:
        raise ValueError("Prepared selection/input protocol changed")
    if sha(protocol["entrypoint"]) != protocol["entrypoint_sha256"]:
        raise ValueError("Frozen inference frontend changed")
    if sha(__file__) != protocol["entrypoint_sha256"]:
        raise ValueError("Execute the actual frozen inference entrypoint; a different frontend is running")
    if sha(Path(protocol["producer_run"])/"run_config.json") != protocol["producer_run_config_sha256"]:
        raise ValueError("Producer training declaration changed")
    return protocol


def lock_selection(protocol, output, rule_evidence=None):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Selected checkpoint lock is immutable")
    run = Path(protocol["producer_run"])
    pointer = json.loads((run/"resume_state.json").read_text())
    if pointer.get("phase") != "complete" or pointer.get("epoch") != len(protocol["selection"]["candidate_epochs"]):
        raise ValueError("Producer has not committed all declared training/validation epochs")
    _, val_cases = read_bags(protocol["validation_bags"], protocol["validation_bags_sha256"], protocol["validation_studies"])
    expected = [{k:c[k] for k in ("StudyInstanceUID", "FileNames")} for c in val_cases]
    candidates = []
    for epoch in protocol["selection"]["candidate_epochs"]:
        root = run/f"epoch_{epoch:02d}_val"
        manifest = json.loads((root/"manifest.json").read_text())
        if manifest["state"] != "complete" or manifest["studies"] != expected:
            raise ValueError("Every candidate epoch must complete the exact full raw validation bags")
        checkpoint = run/f"epoch_{epoch:02d}.pt"
        if sha(checkpoint) != manifest["checkpoint_sha256"] or sha(root/"val_predictions.parquet") != manifest["runtime"]["predictions_sha256"]:
            raise ValueError("Candidate checkpoint/validation predictions changed")
        table = pd.read_csv(root/"val_metrics.csv").set_index("segment")
        if table.index.has_duplicates or set(table.index) != set(GROUPS):
            raise ValueError("Every validation candidate must report the exact all18metric set")
        predictions = pd.read_parquet(root/"val_predictions.parquet")
        required = [f"{g}_{suffix}" for g in GROUPS for suffix in ("sev", "bin")]
        if (predictions.index.has_duplicates or predictions.index.astype(str).tolist() != [str(c["StudyInstanceUID"]) for c in val_cases]
                or not set(required).issubset(predictions) or not np.isfinite(predictions[required].to_numpy(float)).all()):
            raise ValueError("Candidate validation predictions lack full unique all18coverage")
        r = table.reindex(DISTAL).r.to_numpy(float)
        score = float(r.mean()) if np.isfinite(r).all() else None
        candidates.append({"epoch": epoch, "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": sha(checkpoint),
                           "raw_validation_distal_mean_r": score, "validation_manifest_sha256": sha(root/"manifest.json"),
                           "validation_metric_sha256": sha(root/"val_metrics.csv")})
    finite = [c for c in candidates if c["raw_validation_distal_mean_r"] is not None]
    if not finite:
        raise ValueError("No candidate has all four finite validation r values")
    chosen = max(finite, key=lambda c:(c["raw_validation_distal_mean_r"], -c["epoch"]))
    override = None
    if rule_evidence:
        # The producer run declared its own validation-only rule (run_config authorized_variant.selection_rule, e.g. v11:
        # stenosis gate, then lesion AUPRC). The evidence file names the epoch that rule picks; record it and its bytes.
        ev = json.loads(Path(rule_evidence).read_text())
        declared = json.loads((run/"run_config.json").read_text()).get("authorized_variant", {}).get("selection_rule")
        if not declared or ev.get("selection_rule") != declared:
            raise ValueError("Rule evidence must quote the producer's pre-registered selection_rule verbatim")
        chosen = next(c for c in finite if c["epoch"] == int(ev["selected_epoch"]))
        override = {"rule": declared, "evidence": str(Path(rule_evidence).resolve()), "evidence_sha256": sha(Path(rule_evidence))}
    elif sha(run/"best.pt") != chosen["checkpoint_sha256"]:
        raise ValueError("Producer best checkpoint disagrees with the predeclared validation-only choice")
    lock = {"state": "validation_selection_locked", "protocol_sha256": protocol["protocol_sha256"],
            "candidates": candidates, "selected": chosen, "test_used": False, "experiment_role": protocol["experiment_role"],
            "combined_pressure_stenosis_goal_eligible": False, "target_gates_claimed": False}
    if override:
        lock["selected_by_producer_rule"] = override
    lock["selection_lock_sha256"] = digest(lock)
    atomic_json(output, lock)


def activate_runtime(protocol):
    global _RUNTIME, _RUNTIME_SOURCE
    if _RUNTIME is not None:
        if _RUNTIME_SOURCE != protocol["producer_source_sha256"]:
            raise ValueError("A different model runtime is already active in this process")
        return _RUNTIME
    import cv2
    config = json.loads((Path(protocol["producer_run"])/"run_config.json").read_text())
    if config["runtime_versions"] != {"torch": torch.__version__, "numpy": np.__version__, "opencv": cv2.__version__}:
        raise ValueError("Model inference runtime versions differ from the frozen training declaration")
    source = Path(protocol["producer_source"])
    if sha(source/"snapshot_manifest.json") != protocol["producer_source_sha256"]:
        raise ValueError("Frozen model runtime snapshot changed")
    for relative, expected in json.loads((source/"snapshot_manifest.json").read_text())["files"].items():
        if sha(source/relative) != expected:
            raise ValueError("Frozen model runtime bytes changed")
    for name in ("integrated_study", "integrated_model", "integrated_data", "integrated_multilayer"):
        if name in sys.modules and Path(sys.modules[name].__file__).resolve().parent != source:
            raise RuntimeError("Inference must start in a fresh process; mutable worktree modules are already imported")
    sys.path[:0] = [str(source), str(source/"echojepa")]
    _RUNTIME = importlib.import_module("integrated_study")
    _RUNTIME_SOURCE = protocol["producer_source_sha256"]
    return _RUNTIME


class RawBags(Dataset):
    """Only pixels and actual frame provenance; no report/target placeholders."""
    def __init__(self, cases, protocol):
        self.cases, self.protocol = cases, protocol

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        activate_runtime(self.protocol)
        from integrated_data import load_video_clip
        case = self.cases[index]
        loaded = [load_video_clip(path, return_metadata=True, sampling=self.protocol["forward"].get("frame_sampling", "uniform16")) for path in case["FileNames"]]
        return {"uid": str(case["StudyInstanceUID"]), "clips": [a[0] for a in loaded], "video_provenance": [a[1] for a in loaded]}


def one(batch):
    if len(batch) != 1:
        raise ValueError("One raw study per inference batch")
    return batch[0]


def worker_init(_):
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


class StudyOutputs:
    def __init__(self, root, signature):
        self.root, self.signature = Path(root), signature
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, case):
        return self.root/(hashlib.sha256(str(case["StudyInstanceUID"]).encode()).hexdigest()+".json")

    def read(self, case):
        path = self.path(case)
        if not path.exists():
            return None
        value = json.loads(path.read_text())
        checksum = value["record_sha256"]
        if digest({k:v for k,v in value.items() if k != "record_sha256"}) != checksum:
            raise ValueError("Committed per-study output is corrupt")
        if value["signature"] != self.signature or value["StudyInstanceUID"] != str(case["StudyInstanceUID"]) or value["FileNames"] != case["FileNames"]:
            raise ValueError("Per-study output belongs to a different checkpoint/source/input bag")
        return value

    def save(self, case, predictions, audit):
        if self.path(case).exists():
            raise FileExistsError("Committed per-study outputs are never overwritten")
        actual = [v["FileName"] for v in json.loads(audit["video_provenance"])]
        if (actual != case["FileNames"] or audit["measured_encoder_calls"] not in (1, 2)
                or audit["encoder_passes"] != audit["measured_encoder_calls"] or audit["full_views"] != len(actual)
                or str(audit["StudyInstanceUID"]) != str(case["StudyInstanceUID"])):
            raise ValueError("Actual video inputs or measured encoder-call budget differ")
        required = {f"{g}_{suffix}" for g in GROUPS for suffix in ("sev", "bin")}
        if not required.issubset(predictions):
            raise ValueError("A study lacks at least one of the exact all18severity/probability outputs")
        if not all(np.isfinite(v) for v in predictions.values()):
            raise ValueError("A model returned nonfinite outputs")
        value = {"state": "complete", "signature": self.signature, "StudyInstanceUID": str(case["StudyInstanceUID"]),
                 "FileNames": case["FileNames"], "predictions": predictions, "audit": audit}
        value["record_sha256"] = digest(value)
        atomic_json(self.path(case), value)

    def complete(self, cases):
        values = [self.read(c) for c in cases]
        if any(v is None for v in values):
            raise ValueError("Full frozen study coverage is incomplete; no complete prediction manifest may be published")
        frame = pd.DataFrame([{ "StudyInstanceUID": v["StudyInstanceUID"], **v["predictions"]} for v in values]).set_index("StudyInstanceUID")
        if frame.index.has_duplicates or frame.index.tolist() != [str(c["StudyInstanceUID"]) for c in cases]:
            raise ValueError("Merged predictions differ from the fixed full study order")
        required = [f"{g}_{suffix}" for g in GROUPS for suffix in ("sev", "bin")]
        if not set(required).issubset(frame) or not np.isfinite(frame[required].to_numpy(float)).all():
            raise ValueError("Merged predictions do not contain36finite all18outputs per study")
        return frame, pd.DataFrame([v["audit"] for v in values])


def process_start_ticks(pid):
    raw = Path(f"/proc/{pid}/stat").read_text()
    return int(raw[raw.rfind(")")+2:].split()[19])


@contextmanager
def output_lease(out):
    """Hold a kernel lease on a stable inode; metadata never grants ownership."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out/"worker.lock"
    owner = {"pid": os.getpid(), "start_ticks": process_start_ticks(os.getpid()), "host": socket.gethostname()}
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another live producer owns the output directory") from exc
        os.ftruncate(descriptor, 0)
        os.write(descriptor, json.dumps(owner).encode())
        os.fsync(descriptor)
        yield
    finally:
        # Never unlink: a second opener must lock this same inode, including
        # after a crashed process leaves stale owner metadata behind.
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def predict(protocol, args):
    _guarded_inference(protocol, args, smoke_only=False)


def _guarded_inference(protocol, args, *, smoke_only):
    with output_lease(args.out):
        manifest = Path(args.out)/"manifest.json"
        if manifest.exists() and json.loads(manifest.read_text()).get("state") == "complete":
            raise FileExistsError("Completed inference outputs are immutable; use a new explicit version")
        try:
            _run_inference(protocol, args, smoke=smoke_only)
            if getattr(args, "wandb", False):
                import wandb
                out = Path(args.out)
                result = json.loads(manifest.read_text())
                run = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step3-seg-aware",
                                 job_type="training-input-engineering-smoke" if smoke_only else "fixed-raw-stenosis-control",
                                 name=out.name, config={"split": "train" if smoke_only else "test", "engineering_smoke_only": smoke_only,
                                                       "protocol_sha256": protocol["protocol_sha256"], "checkpoint_sha256": result["checkpoint_sha256"],
                                                       "target_gates_claimed": False}, dir=str(out))
                split = "train" if smoke_only else "test"
                audit = pd.read_csv(out/f"{split}_pass_audit.csv")
                log = {"runtime/measured_encoder_calls_max": int(audit.measured_encoder_calls.max()),
                       "runtime/peak_allocated_gib": float(audit.peak_allocated_gib.max()),
                       "runtime/studies": len(audit), "runtime/pass_audit": wandb.Table(dataframe=audit.drop(columns="video_provenance"))}
                if (out/"engineering_masks.png").exists():
                    log["engineering/own_masks"] = wandb.Image(str(out/"engineering_masks.png"))
                run.log(log)
                run.summary.update({"engineering_smoke_only": smoke_only, "combined_goal_certified": False,
                                    "target_gates_claimed": False, "split": split})
                (out/"wandb_url.txt").write_text(run.url+"\n")
                run.finish()
        except BaseException as exc:
            atomic_json(Path(args.out)/f"failure_{time.time_ns()}.json", {"state": "failed", "error": repr(exc),
                        "split": "train" if smoke_only else "test", "engineering_smoke_only": smoke_only,
                        "protocol_sha256": protocol["protocol_sha256"], "checkpoint_selected_by_this_command": False,
                        "per_study_commits_preserved": True})
            raise


def smoke(protocol, args):
    _guarded_inference(protocol, args, smoke_only=True)


def _run_inference(protocol, args, *, smoke):
    config = json.loads((Path(protocol["producer_run"])/"run_config.json").read_text())
    if smoke:
        payload, cases = read_bags(args.training_bags)
        if payload.get("split") != "train" or payload.get("manifest_kind") != "training_engineering_inputs" or not 3 <= len(cases) <= 4:
            raise ValueError("Smoke requires3–4explicit TRAIN engineering bags")
        if not any(len(c["FileNames"]) == 12 for c in cases):
            raise ValueError("Engineering smoke must include a complete max12-view bag")
        train_path = Path(config["readability_root"])/"train_bags.json"
        if sha(train_path) != config["file_bindings"]["train_bags"]["sha256"]:
            raise ValueError("Producer TRAIN bag manifest changed")
        all_train = json.loads(train_path.read_text())
        if all_train["state"] != "frozen":
            raise ValueError("Producer TRAIN bag manifest is not frozen")
        exact_train = {str(c["StudyInstanceUID"]):c["FileNames"] for c in all_train["studies"]}
        if any(exact_train.get(str(c["StudyInstanceUID"])) != c["FileNames"] for c in cases):
            raise ValueError("Engineering inputs are not exact producer TRAIN bags")
        checkpoint, checkpoint_sha = str(Path(args.engineering_state).resolve()), sha(args.engineering_state)
        selection_sha, input_sha, split = None, sha(args.training_bags), "train"
    else:
        selected = json.loads(Path(args.selection_lock).read_text())
        if selected["state"] != "validation_selection_locked" or selected["protocol_sha256"] != protocol["protocol_sha256"]:
            raise ValueError("A matching completed validation-only checkpoint lock is required")
        if digest({k:v for k,v in selected.items() if k != "selection_lock_sha256"}) != selected["selection_lock_sha256"]:
            raise ValueError("Selected checkpoint lock changed")
        checkpoint = selected["selected"]["checkpoint"]
        checkpoint_sha = selected["selected"]["checkpoint_sha256"]
        if sha(checkpoint) != checkpoint_sha:
            raise ValueError("Selected model checkpoint bytes changed")
        _, cases = read_bags(protocol["raw_bags"], protocol["raw_bags_sha256"], protocol["fixed_pre_exclusion_studies"])
        selection_sha, input_sha, split = selected["selection_lock_sha256"], protocol["raw_bags_sha256"], "test"
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    signature = digest({"protocol": protocol["protocol_sha256"], "selection": selection_sha, "split": split,
                        "checkpoint": checkpoint_sha, "input_sha256": input_sha, "forward": protocol["forward"]})
    access = {"state": "before_model_and_video_access", "split": split, "engineering_smoke_only": smoke,
              "checkpoint": checkpoint, "checkpoint_sha256": checkpoint_sha, "input_bags_sha256": input_sha,
              "protocol_sha256": protocol["protocol_sha256"], "source_sha256": protocol["producer_source_sha256"],
              "entrypoint_sha256": protocol["entrypoint_sha256"], "signature": signature,
              "required_studies": len(cases), "studies": cases, "selection_lock_used": not smoke,
              "selection_lock_sha256": selection_sha, "target_gates_claimed": False}
    receipt = out/"access_receipt.json"
    if receipt.exists() and json.loads(receipt.read_text()) != access:
        raise ValueError("Recovery receipt differs from checkpoint/source/data protocol")
    atomic_json(receipt, access)
    store = StudyOutputs(out/"studies", signature)
    missing = [c for c in cases if store.read(c) is None]
    runtime = activate_runtime(protocol)
    torch.set_num_threads(4)
    from integrated_cache import memory_limit
    memory_limit(args.device, protocol["runtime_budget"]["GPU_memory_cap_gib"])
    model_args = SimpleNamespace(**{**config["training"], **{k:v for k,v in protocol["forward"].items() if k in ("full_res", "crop_res", "max_views", "crops_per_group")},
                                    "checkpoint": config["training"]["checkpoint"] if smoke else checkpoint, "device": args.device, "train_blocks": 0})
    model, lineage, physiology_config = runtime.load_model(model_args)
    if smoke:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (state.get("schema") != "deepcoro.training_state.v1" or state["bindings"]["configuration_sha256"] != digest(config)
                or state["bindings"]["source_snapshot_sha256"] != protocol["producer_source_sha256"]):
            raise ValueError("Engineering state is not a committed state from this exact producer/source")
        model.load_state_dict(state["model"], strict=True)
        lineage = {**lineage, "engineering_smoke_only": True, "engineering_training_cursor": state["progress"]["next_study"], "validated": False}
        del state
    if tuple(model.groups) != GROUPS:
        raise ValueError("Selected model does not contain the exact all18 stenosis groups")
    model.eval()
    side_lookup = side_lookup_for_model(model, protocol)  # v18 only; None for every earlier producer
    options = {"batch_size": 1, "collate_fn": one, "num_workers": args.workers,
               "generator": torch.Generator().manual_seed(0), "worker_init_fn": worker_init}
    if args.workers:
        options.update(multiprocessing_context="spawn", persistent_workers=True, prefetch_factor=1, timeout=180)
    loader = DataLoader(RawBags(missing, protocol), **options)
    started = time.monotonic()
    atomic_json(out/"manifest.json", {"state": "running", "split": split, "engineering_smoke_only": smoke, "input_protocol": protocol["input_protocol"], "checkpoint_sha256": checkpoint_sha,
                                    "protocol_sha256": protocol["protocol_sha256"], "signature": signature, "required_studies": len(cases),
                                    "already_committed_studies": len(cases)-len(missing), "target_gates_claimed": False})
    with torch.inference_mode():
        for case, sample in zip(missing, loader, strict=True):
            if time.monotonic()-started > (300 if smoke else protocol["runtime_budget"]["prediction_wall_limit_seconds"]):
                raise TimeoutError("Fixed inference wall budget reached; per-study commits retained for exact recovery")
            forward_start = time.monotonic()
            result, sides = study_forward(runtime, model, sample["clips"], model_args, case["FileNames"], side_lookup)
            prediction = {}
            for group, severity, binary in zip(model.groups, result["severity"].float().cpu().tolist(), result["binary_probability"].float().cpu().tolist()):
                prediction.update({f"{group}_sev": float(severity), f"{group}_bin": float(binary)})
            if "physiology" in result:
                prediction.update({k:float(v.float().cpu().reshape(-1)[0]) for k,v in result["physiology"].items()})
            prediction.update(v18_prediction_columns(result, model.groups))  # {} unless the model has v18 outputs
            prediction.update(v19_prediction_columns(result, model.groups))  # {} unless the model has the v19 occluded head
            audit = {"StudyInstanceUID": sample["uid"], "full_views": len(sample["clips"]), "own_mask_crops": len(result["crop_specs"]),
                     "encoder_passes": result["encoder_passes"], "measured_encoder_calls": result["measured_encoder_calls"],
                     "video_provenance": json.dumps(sample["video_provenance"]), "seconds": time.monotonic()-forward_start,
                     "peak_allocated_gib": torch.cuda.max_memory_allocated(args.device)/1024**3 if str(args.device).startswith("cuda") else 0}
            if sides is not None:  # v18 only: the per-video sides actually given to the model
                audit["run_sides"] = json.dumps(sides)
            if sample["uid"] != str(case["StudyInstanceUID"]):
                raise ValueError("Pixel loader changed frozen study order")
            store.save(case, prediction, audit)
            if smoke and not (out/"engineering_masks.png").exists():
                runtime.study_mask_image(result, sample["clips"][0], out/"engineering_masks.png")
            del result
    frame, audit = store.complete(cases)
    path = out/f"{split}_predictions.parquet"
    temporary = out/f"{split}_predictions.partial.parquet"
    frame.to_parquet(temporary)
    temporary.replace(path)
    audit.to_csv(out/f"{split}_pass_audit.csv", index=False)
    runtime.write_complete_manifest(out/"manifest.json", path, audit, checkpoint, protocol["input_protocol"], lineage=lineage, split=split,
                                    base={"protocol_sha256": protocol["protocol_sha256"], "selection_lock_sha256": selection_sha,
                                          "model_source_sha256": protocol["producer_source_sha256"], "entrypoint_sha256": protocol["entrypoint_sha256"],
                                          "raw_bags_sha256": input_sha, "required_studies": len(cases), "experiment_role": "training_engineering_smoke" if smoke else protocol["experiment_role"],
                                          "engineering_smoke_only": smoke, "selection_lock_used": not smoke,
                                          "combined_pressure_stenosis_goal_eligible": bool(physiology_config) and protocol["combined_pressure_stenosis_goal_eligible"],
                                          "max_measured_encoder_calls": int(audit.measured_encoder_calls.max()), "clinical_outcomes_read": False,
                                          "peak_allocated_gib": float(audit.peak_allocated_gib.max()),
                                          "seconds_this_invocation": time.monotonic()-started,
                                          "test_metrics_computed": False, "target_gates_claimed": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "lock-selection", "predict", "smoke"))
    parser.add_argument("--run")
    parser.add_argument("--bags")
    parser.add_argument("--protocol")
    parser.add_argument("--selection-lock")
    parser.add_argument("--rule-evidence", help="lock-selection: JSON naming the epoch chosen by the producer run's own pre-registered rule")
    parser.add_argument("--training-bags")
    parser.add_argument("--engineering-state")
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--bags-kind", choices=("raw", "curated"), default="raw")
    parser.add_argument("--memory-gb", type=float, default=8, help="prepare: GPU memory cap bound into the protocol")
    parser.add_argument("--wall-seconds", type=float, default=10800, help="prepare: prediction wall limit bound into the protocol")
    parser.add_argument("--seconds-per-video", type=float, default=.26428129620450935, help="prepare: runtime estimate only")
    args = parser.parse_args()
    if args.command == "prepare":
        if not args.run or not args.bags:
            parser.error("prepare requires --run and --bags")
        prepare(args)
    else:
        if not args.protocol:
            parser.error("--protocol is required")
        protocol = read_protocol(args.protocol)
        if args.command == "lock-selection":
            lock_selection(protocol, args.out, args.rule_evidence)
        elif args.command == "smoke":
            if not args.training_bags or not args.engineering_state:
                parser.error("smoke requires --training-bags and --engineering-state; it never accepts a production selection lock")
            smoke(protocol, args)
        else:
            if not args.selection_lock:
                parser.error("predict requires the immutable completed --selection-lock")
            predict(protocol, args)


if __name__ == "__main__":
    main()
