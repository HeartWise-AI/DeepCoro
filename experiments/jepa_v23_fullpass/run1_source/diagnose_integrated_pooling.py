"""TRAIN-only pooling diagnostics, separate from frozen production inference.

Records actual gated MIL instance weights and actual crop query/mask softmax
weights from the same forward. Full-view mask coefficients come from the
model's own returned mask fractions. These routing quantities are not causal
pixel attribution, and the full-view projection also receives global features.
Preparing a plan does not load a model/video, use validation/test, or run a GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.overrides import TorchFunctionMode
import torch.nn.functional as F


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8 << 20), b""):
            value.update(block)
    return value.hexdigest()


def atomic(path, value):
    path = Path(path)
    tmp = path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


class CropSoftmaxCapture(TorchFunctionMode):
    """Read softmax results without replacing values or adding model calls."""
    def __init__(self, token_count):
        super().__init__()
        self.token_count, self.values = token_count, []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        value = func(*args, **(kwargs or {}))
        if (getattr(func, "__name__", "") == "softmax" and isinstance(value, torch.Tensor)
                and value.ndim == 2 and value.shape[-1] == self.token_count):
            self.values.append(value.detach().float().cpu())
        return value


class PoolingTrace:
    def __init__(self, model, crop_res):
        self.model = model
        self.mode = CropSoftmaxCapture(8*(crop_res//16)**2)
        self.encoder_outputs = []
        self.handle = None

    def __enter__(self):
        def encoded(module, args, output):
            if not isinstance(output, torch.Tensor):
                raise ValueError("Pooling diagnostic expects shared encoder token tensors")
            self.encoder_outputs.append({"shape": list(output.shape), "dtype": output.dtype})
        self.handle = self.model.enc.register_forward_hook(encoded)
        self.mode.__enter__()
        return self

    def __exit__(self, *error):
        try:
            return self.mode.__exit__(*error)
        finally:
            if self.handle is not None:
                self.handle.remove()

    def extract(self, result, classes):
        calls = len(self.encoder_outputs)
        if calls not in (1, 2) or calls != result["encoder_passes"]:
            raise ValueError("Diagnostics changed or misreported the shared-encoder pass budget")
        fractions = result["mask_fractions"].detach().float().cpu()
        v, n, _ = fractions.shape
        token_dtype = self.encoder_outputs[0]["dtype"]
        full, crops, instances, captured = [], {}, [], 0
        for gi, group in enumerate(result["groups"]):
            fraction = fractions[:, :, classes[group]].sum(-1)
            mass = fraction.sum(1)
            # Source arithmetic casts the numerator to token dtype before
            # multiplication, while the denominator remains float32. Sums may
            # differ slightly from1, or be<1 under the source1e-6mass clamp.
            coefficient = fraction.to(token_dtype).float()/mass[:, None].clamp_min(1e-6)
            full.append(coefficient)
            chosen = [i for i,s in enumerate(result["crop_specs"]) if s.group == gi]
            if chosen:
                if captured >= len(self.mode.values):
                    raise ValueError("Actual crop softmax was not captured; do not substitute fabricated weights")
                weights = self.mode.values[captured]
                captured += 1
                if weights.shape[0] != len(chosen) or not torch.allclose(weights.sum(-1), torch.ones(len(chosen)), atol=2e-5, rtol=0):
                    raise ValueError("Captured crop query/mask weights have wrong shape or normalization")
                for row, crop in enumerate(chosen):
                    crops[crop] = weights[row]
            attention = result["bag_attention"][gi].detach().float().cpu()
            if len(attention) != len(chosen)+v or not torch.isfinite(attention).all() or (attention < 0).any() or abs(float(attention.sum())-1) > 2e-5:
                raise ValueError("Actual gated instance weights have invalid ordering/normalization")
            for i, crop in enumerate(chosen):
                spec = result["crop_specs"][crop]
                instances.append({"group": group, "group_index": gi, "kind": "own_crop", "video_index": spec.video,
                                  "crop_index": crop, "weight": float(attention[i]), "source_mask_mass": float(spec.mass)})
            for i in range(v):
                instances.append({"group": group, "group_index": gi, "kind": "full_view", "video_index": i,
                                  "crop_index": -1, "weight": float(attention[len(chosen)+i]), "source_mask_mass": float(mass[i])})
        if captured != len(self.mode.values) or len(crops) != len(result["crop_specs"]):
            raise ValueError("Captured functional softmax order does not match own-crop group order")
        return {"full_mask_coefficients": torch.stack(full), "crop_softmax_weights": crops,
                "instance_rows": instances, "encoder_calls": calls,
                "encoder_output_shapes": [r["shape"] for r in self.encoder_outputs]}


def verify_training(config, inputs_path):
    inputs = json.loads(Path(inputs_path).read_text())
    if inputs.get("split") != "train" or inputs.get("manifest_kind") != "training_engineering_inputs":
        raise ValueError("Pooling diagnostics accept explicitly pinned TRAIN engineering bags only")
    train_path = Path(config["readability_root"])/"train_bags.json"
    if sha(train_path) != config["file_bindings"]["train_bags"]["sha256"]:
        raise ValueError("Frozen TRAIN inputs changed")
    mapping = {str(c["StudyInstanceUID"]):c["FileNames"] for c in json.loads(train_path.read_text())["studies"]}
    cases = inputs["studies"]
    if not 1 <= len(cases) <= 4 or len({str(c["StudyInstanceUID"]) for c in cases}) != len(cases):
        raise ValueError("Use at most4unique fixed TRAIN studies for this bounded diagnostic")
    if any(mapping.get(str(c["StudyInstanceUID"])) != c["FileNames"] for c in cases):
        raise ValueError("A diagnostic bag is not an exact frozen TRAIN input")
    return cases


def prepare(args):
    out, run = Path(args.out).resolve(), Path(args.producer).resolve()
    if (out/"plan.json").exists():
        raise FileExistsError("Prepared TRAIN diagnostic plans are immutable")
    config_path = run/"run_config.json"
    config = json.loads(config_path.read_text())
    cases = verify_training(config, args.training_bags)
    out.mkdir(parents=True, exist_ok=True)
    source = out/"source"/Path(__file__).name
    source.parent.mkdir(exist_ok=True)
    shutil.copy2(__file__, source)
    plan = {"state": "prepared_not_executed", "split": "train", "producer_run": str(run),
            "producer_config_sha256": sha(config_path), "model_source_sha256": config["source_snapshot_sha256"],
            "training_inputs": str(Path(args.training_bags).resolve()), "training_inputs_sha256": sha(args.training_bags),
            "engineering_state": str(Path(args.engineering_state).resolve()), "engineering_state_sha256": sha(args.engineering_state),
            "helper_source": str(source), "helper_source_sha256": sha(source), "study_view_counts": [len(c["FileNames"]) for c in cases],
            "groups_to_plot": ["dist_lad", "dist_lcx", "pda", "posterolateral"],
            "quantities": ["actual gated MIL weights over own crops then full views", "actual crop query-plus-mask softmax weights",
                           "full-view own-mask coefficients before token-product/reduction rounding"],
            "pass_policy": "same one forward/study; capture reads existing softmax outputs; measured1or2encoder calls; no extra encoder/backward",
            "GPU_plan": {"allocator_cap_gib": 8, "studies_max": 4, "wall_seconds_max": 300,
                         "estimate": "same4bag frontend smoke took32.5s; plotting/tracing adds CPU overhead; plan<5minutes",
                         "allocation": "not allocated or queued; requires a separately coordinated available GPU"},
            "output_plan": ["all18instance_weights.csv", "all18pooling_arrays.npz", "per-distal instance bars and raw-frame/full/crop coefficient overlays", "frame/FPS/native-box provenance"],
            "test_or_validation_inputs_read": False, "production_source_changed": False, "attention_is_causal_attribution": False,
            "limitation": "Full-view view_proj also receives global token means and mask mass; routing weights are not signed feature contributions or accuracy evidence",
            "target_gates_claimed": False}
    atomic(out/"plan.json", plan)
    print(json.dumps({"plan": str(out/"plan.json"), "state": plan["state"], "study_view_counts": plan["study_view_counts"],
                      "GPU_work_run": False, "production_source_changed": False}, indent=2), flush=True)


def plot_group(path, group, result, trace, clips, provenance, source_model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in trace["instance_rows"] if r["group"] == group]
    gi = list(result["groups"]).index(group)
    full_rows = [r for r in rows if r["kind"] == "full_view"]
    best = max(full_rows, key=lambda r:r["weight"])
    vi = best["video_index"]
    coefficients = trace["full_mask_coefficients"][gi, vi]
    side = int((coefficients.numel()/8)**.5)
    full_map = coefficients.reshape(8, side, side)
    crop_rows = [r for r in rows if r["kind"] == "own_crop"]
    crop_image = crop_map = None
    if crop_rows:
        selected = max(crop_rows, key=lambda r:r["weight"])
        index = selected["crop_index"]
        spec = result["crop_specs"][index]
        crop_map = trace["crop_softmax_weights"][index].reshape(8, side, side)
        crop_image = source_model.crop_tensor(clips[spec.video].cpu(), spec.boxes.detach().cpu(), 224)
    fig, axes = plt.subplots(3, 4, figsize=(14, 10))
    for axis in axes.flat:
        axis.axis("off")
    labels = [f"{'crop' if r['kind']=='own_crop' else 'view'}{r['video_index']+1}" for r in rows]
    axes[0, 0].axis("on")
    axes[0, 0].bar(range(len(rows)), [r["weight"] for r in rows], color=["darkorange" if r["kind"] == "own_crop" else "steelblue" for r in rows])
    axes[0, 0].set_xticks(range(len(rows)), labels, rotation=70, fontsize=6)
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].set_title("Actual gated instance weights")
    axes[0, 1].text(0, .9, "TRAIN engineering diagnostic\nOwn crops precede full views in the bag.\n\nFull-view projection also uses global tokens.\nThese are routing weights, not causal attribution.\n\nNo reference mask or outcome is used.", va="top", fontsize=9)
    maxima = float(full_map.max()) or 1
    for column, frame in enumerate((0, 5, 10, 15)):
        image = F.interpolate(clips[vi][frame:frame+1, None].cpu(), (224, 224), mode="bilinear", align_corners=False)[0, 0]
        axes[1, column].imshow(image, cmap="gray", vmin=0, vmax=1)
        axes[1, column].imshow(F.interpolate(full_map[frame//2][None, None], (224, 224), mode="bilinear", align_corners=False)[0, 0], cmap="magma", alpha=.65, vmin=0, vmax=maxima)
        axes[1, column].set_title(f"Full view{vi+1}: native frame{provenance[vi]['frame_indices'][frame]}\nOwn-mask coefficient")
        if crop_image is not None:
            axes[2, column].imshow(crop_image[frame], cmap="gray", vmin=0, vmax=1)
            axes[2, column].imshow(F.interpolate(crop_map[frame//2][None, None], (224, 224), mode="bilinear", align_corners=False)[0, 0], cmap="magma", alpha=.65, vmin=0, vmax=float(crop_map.max()) or 1)
            axes[2, column].set_title("Actual crop query/mask softmax")
        else:
            axes[2, column].text(.1, .5, "No own-mask crop generated", fontsize=10)
    fig.suptitle(group+": mask-guided pooling; full and crop heatmap scales are separate")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run(args):
    plan = json.loads(Path(args.plan).read_text())
    if sha(__file__) != plan["helper_source_sha256"] or sha(plan["engineering_state"]) != plan["engineering_state_sha256"] or sha(plan["training_inputs"]) != plan["training_inputs_sha256"]:
        raise ValueError("Run the exact prepared helper/checkpoint/TRAIN input bytes")
    root = Path(plan["producer_run"])
    if sha(root/"run_config.json") != plan["producer_config_sha256"]:
        raise ValueError("Producer declaration changed")
    config = json.loads((root/"run_config.json").read_text())
    cases = verify_training(config, plan["training_inputs"])
    source = root/"source"
    if sha(source/"snapshot_manifest.json") != plan["model_source_sha256"]:
        raise ValueError("Model source snapshot changed")
    for relative, expected in json.loads((source/"snapshot_manifest.json").read_text())["files"].items():
        if sha(source/relative) != expected:
            raise ValueError("Model runtime source changed")
    if any(name in sys.modules for name in ("integrated_model", "integrated_study")):
        raise RuntimeError("Use a fresh process so the frozen model modules resolve unambiguously")
    sys.path[:0] = [str(source), str(source/"echojepa")]
    runtime = importlib.import_module("integrated_study")
    model_source = importlib.import_module("integrated_model")
    data = importlib.import_module("integrated_data")
    importlib.import_module("integrated_cache").memory_limit(args.device, 8)
    torch.set_num_threads(4)
    model_args = SimpleNamespace(**{**config["training"], "device": args.device, "train_blocks": 0})
    model, _, _ = runtime.load_model(model_args)
    state = torch.load(plan["engineering_state"], map_location="cpu", weights_only=False)
    binding = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if (state.get("schema") != "deepcoro.training_state.v1" or state["bindings"]["configuration_sha256"] != binding
            or state["bindings"]["source_snapshot_sha256"] != plan["model_source_sha256"]):
        raise ValueError("Diagnostic state does not belong to the frozen TRAIN producer")
    model.load_state_dict(state["model"], strict=True)
    del state
    model.eval()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out/"manifest.json").exists() or list(out.glob("train_case_*")):
        raise FileExistsError("Diagnostic artifacts are immutable; use a new explicit version")
    start, all_rows, audits = time.monotonic(), [], []
    with torch.inference_mode():
        for case_index, case in enumerate(cases):
            if time.monotonic()-start > 300:
                raise TimeoutError("Bounded TRAIN diagnostic budget reached")
            loaded = [data.load_video_clip(f, return_metadata=True) for f in case["FileNames"]]
            clips, provenance = [a[0] for a in loaded], [a[1] for a in loaded]
            with PoolingTrace(model, model_args.crop_res) as captured:
                result = runtime.measured_forward(model, clips, model_args)
            trace = captured.extract(result, model_source.SEGMENT_CLASSES)
            case_dir = out/f"train_case_{case_index:02d}"
            case_dir.mkdir(exist_ok=True)
            arrays = {"full_mask_coefficients": trace["full_mask_coefficients"].numpy(),
                      **{f"crop_softmax_{i:02d}":w.numpy() for i,w in trace["crop_softmax_weights"].items()}}
            np.savez_compressed(case_dir/"pooling_arrays.npz", **arrays)
            all_rows.extend({"case_index": case_index, "StudyInstanceUID": str(case["StudyInstanceUID"]),
                             "FileName": case["FileNames"][r["video_index"]], **r} for r in trace["instance_rows"])
            for group in plan["groups_to_plot"]:
                plot_group(case_dir/f"pooling_{group}.png", group, result, trace, clips, provenance, model_source)
            audits.append({"StudyInstanceUID": str(case["StudyInstanceUID"]), "FileNames": case["FileNames"], "video_provenance": provenance,
                           "encoder_calls": trace["encoder_calls"], "encoder_output_shapes": trace["encoder_output_shapes"],
                           "native_crop_boxes": [{"video_index":s.video, "group_index":s.group, "boxes":s.boxes.detach().cpu().tolist()} for s in result["crop_specs"]]})
            del result
    pd.DataFrame(all_rows).to_csv(out/"all18_instance_weights.csv", index=False)
    atomic(out/"manifest.json", {"state": "complete", "split": "train", "engineering_only": True,
            "helper_source_sha256": plan["helper_source_sha256"], "engineering_state_sha256": plan["engineering_state_sha256"],
            "model_source_sha256": plan["model_source_sha256"], "seconds": time.monotonic()-start, "studies": audits,
            "max_encoder_calls": max(a["encoder_calls"] for a in audits), "additional_encoder_calls_for_diagnostics": 0,
            "actual_crop_softmax_captured": True, "test_or_validation_inputs_read": False, "causal_attribution_claimed": False, "target_gates_claimed": False})
    if args.wandb:
        import wandb
        session = wandb.init(entity="mhi_ai", project="deepcoro-segmentation", group="step3-seg-aware",
                             job_type="train-pooling-diagnostic", name=out.name,
                             config={"split": "train", "engineering_only": True, "model_source_sha256": plan["model_source_sha256"],
                                     "engineering_state_sha256": plan["engineering_state_sha256"], "causal_attribution_claimed": False})
        session.log({"pooling/instance_weights": wandb.Table(dataframe=pd.DataFrame(all_rows).drop(columns=["StudyInstanceUID", "FileName"])),
                     "pooling/encoder_calls_max": max(a["encoder_calls"] for a in audits),
                     **{f"pooling/case_{i:02d}_{group}":wandb.Image(str(out/f"train_case_{i:02d}"/f"pooling_{group}.png"))
                        for i in range(len(cases)) for group in plan["groups_to_plot"]}})
        (out/"wandb_url.txt").write_text(session.url+"\n")
        session.summary.update({"split": "train", "additional_encoder_calls": 0, "target_gates_claimed": False})
        session.finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--producer")
    parser.add_argument("--training-bags")
    parser.add_argument("--engineering-state")
    parser.add_argument("--plan")
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        if not args.producer or not args.training_bags or not args.engineering_state:
            parser.error("prepare requires explicit producer,TRAIN bags,and engineering state")
        prepare(args)
    else:
        if not args.plan:
            parser.error("run requires an immutable prepared plan")
        run(args)


if __name__ == "__main__":
    main()
