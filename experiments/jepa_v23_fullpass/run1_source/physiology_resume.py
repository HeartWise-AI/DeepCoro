"""Atomic optimizer/RNG/cursor checkpoints for immutable strict pressure folds."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

SCHEMA = "strict-pressure-resume-v1"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, data):
    temp = Path(str(path) + ".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def capture_rng(device):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch_cpu=torch.get_rng_state(),
                torch_cuda=torch.cuda.get_rng_state(device).cpu() if str(device).startswith("cuda") else None)


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None:
        torch.cuda.set_rng_state(state["torch_cuda"], device)


def study_order(n, seed, epoch, ordered=False):
    if ordered:
        return list(range(n))
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed+epoch)).tolist()


def augmentation_rng(seed, epoch, uid):
    digest = hashlib.sha256(f"{seed}|{epoch}|{uid}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


class Checkpoints:
    def __init__(self, folder, expected):
        self.root = Path(folder) / "resume_states"
        self.root.mkdir(exist_ok=True)
        self.pointer = self.root / "latest.json"
        self.expected = expected

    def save(self, model, optimizer, device, epoch, cursor, extra):
        path = self.root / f"epoch_{epoch:02d}_cursor_{cursor:06d}_{time.time_ns()}.pt"
        temp = Path(str(path) + ".tmp")
        state = dict(schema=SCHEMA, expected=self.expected, epoch=epoch, cursor=cursor,
                     model={k: v.detach().cpu() for k, v in model.state_dict().items()},
                     optimizer=optimizer.state_dict(), rng=capture_rng(device), extra=extra)
        torch.save(state, temp)
        temp.replace(path)
        pointer = dict(schema=SCHEMA, checkpoint=path.name, sha256=sha(path), epoch=epoch, cursor=cursor)
        atomic_json(self.pointer, pointer)
        # Per-epoch inference checkpoints are retained separately. Only obsolete
        # intermediate resume states created by this helper are collected.
        older = sorted((p for p in self.root.glob("epoch_*_cursor_*.pt") if p != path), key=lambda p: p.stat().st_mtime, reverse=True)
        for previous in older[1:]:
            previous.unlink()
        return pointer

    def load(self, model, optimizer, device):
        pointer = json.loads(self.pointer.read_text())
        if pointer["schema"] != SCHEMA:
            raise ValueError("Resume pointer schema differs")
        path = self.root / pointer["checkpoint"]
        if sha(path) != pointer["sha256"]:
            raise ValueError("Resume checkpoint bytes differ from committed hash")
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["schema"] != SCHEMA or state["expected"] != self.expected:
            raise ValueError("Resume source/data/recipe fingerprints differ")
        if state["epoch"] != pointer["epoch"] or state["cursor"] != pointer["cursor"]:
            raise ValueError("Resume cursor contradicts committed pointer")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"], device)
        model_equal = all(torch.equal(v.detach().cpu(),state["model"][k]) for k,v in model.state_dict().items())
        current_optimizer = optimizer.state_dict()
        optimizer_equal = current_optimizer["param_groups"] == state["optimizer"]["param_groups"]
        for key, values in current_optimizer["state"].items():
            for name,value in values.items():
                previous = state["optimizer"]["state"][key][name]
                optimizer_equal &= (torch.equal(value.detach().cpu(),previous.detach().cpu())
                                    if torch.is_tensor(value) else value==previous)
        rng_cpu_equal = torch.equal(torch.get_rng_state(),state["rng"]["torch_cpu"])
        rng_cuda_equal = (torch.equal(torch.cuda.get_rng_state(device).cpu(),state["rng"]["torch_cuda"])
                          if state["rng"]["torch_cuda"] is not None else True)
        if not (model_equal and optimizer_equal and rng_cpu_equal and rng_cuda_equal):
            raise RuntimeError("Committed model/optimizer/RNG restoration was not exact")
        atomic_json(self.root / "last_recovery_audit.json",dict(epoch=state["epoch"],cursor=state["cursor"],
                    checkpoint_sha256=pointer["sha256"],model_tensors_exact=model_equal,
                    optimizer_tensors_and_groups_exact=bool(optimizer_equal),torch_cpu_rng_exact=rng_cpu_equal,
                    selected_cuda_rng_exact=rng_cuda_equal,device=str(device)))
        return state
