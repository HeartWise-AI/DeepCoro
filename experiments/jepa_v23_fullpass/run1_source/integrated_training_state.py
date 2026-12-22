"""Deterministic sampled study plans and atomic resumable training states."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from experiment_protocol import write_json_atomic
from integrated_data import sha256_file


def json_fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def population_fingerprint(rows, groups):
    records = []
    for row in rows.itertuples():
        labels = [float(getattr(row, f"{g}_stenosis")) for g in groups]
        labels = [v if np.isfinite(v) else None for v in labels]
        records.append([str(row.uid), str(row.patient_id_anon), list(row.files), labels])
    return json_fingerprint(records)


def get_sampling_plan(path, rows, groups, *, epochs, visits_per_epoch, positive_share=.5, seed=0, positive_segments=None, post_share=0.0, postpci_share=0.0,
                      occluded_oversample=1.0, timi_slow_share=0.0, timi_slow_uids=None):
    """positive_segments=None: positive = any distal stenosis>0. A list: segment-balanced positives, i.e. each
    positive visit first draws one listed segment uniformly, then a study with stenosis>0 in that segment.
    occluded_oversample (v19 D, default 1.0 = off, the exact pre-v19 draws): within the positive and other pools of the main
    (pre-PCI) rows, a study with any segment labelled >= 99% is drawn with this relative weight (quotas unchanged).
    timi_slow_share (timi_flow_v1 stage 1, default 0.0 = off, the exact pre-TIMI draws): round(share x all visits) visits per
    epoch are drawn with replacement from the main rows listed in timi_slow_uids (slow-flow studies) and taken out of the main
    quota; they are drawn after every other pool, before the shuffle."""
    if not 0 <= positive_share <= 1 or visits_per_epoch < 1:
        raise ValueError("Invalid sampled training budget/enrichment fraction")
    population = rows
    total_visits = visits_per_epoch
    post_ids = rows.uid.astype(str).str.endswith(("::post", "::pressure", "::lesion")).to_numpy()  # extra-row pool (v10 post-PCI, v12 pressure)
    npp = 0
    if postpci_share:  # v15: '::post' rows are their own pool with their own share of all visits
        pp_ids = rows.uid.astype(str).str.endswith("::post").to_numpy()
        if not pp_ids.any():
            raise ValueError("postpci_share requested but the population has no '::post' rows")
        npp = int(round(visits_per_epoch*postpci_share))
        pp_pool = rows.uid[pp_ids].astype(str).to_numpy()
        rows, post_ids = rows[~pp_ids], post_ids[~pp_ids]
        visits_per_epoch = visits_per_epoch-npp
    npost = int(round(visits_per_epoch*post_share)) if post_share else 0
    if npost and not post_ids.any():
        raise ValueError("post_share requested but the population has no '::post'/'::pressure' rows")
    extra_pool = rows.uid[post_ids].astype(str).to_numpy()
    if post_share:
        rows = rows[~post_ids]
        visits_per_epoch = visits_per_epoch-npost
    nslow = 0
    if timi_slow_share:  # timi_flow_v1 stage 1: slow-flow pool out of the main (pre-PCI) rows
        main_ids = set(rows.uid.astype(str))
        slow_pool = np.array(sorted({str(u) for u in (timi_slow_uids or ())} & main_ids), dtype=object)
        if not len(slow_pool):
            raise ValueError("timi_slow_share requested but no slow-flow study is among the main training rows")
        nslow = int(round(total_visits*timi_slow_share))
        visits_per_epoch = visits_per_epoch-nslow
    distal = [f"{g}_stenosis" for g in (positive_segments or ("dist_lad", "dist_lcx", "pda", "posterolateral"))]
    positive = rows[distal].gt(0).any(axis=1).to_numpy()
    pos, neg = rows.uid[positive].astype(str).to_numpy(), rows.uid[~positive].astype(str).to_numpy()
    npos = int(round(visits_per_epoch*positive_share))
    if (npos and not len(pos)) or (visits_per_epoch-npos and not len(neg)):
        raise ValueError("Requested enrichment strata are not both available")
    declaration = {"schema": "deepcoro.sampled_study_plan.v1", "epochs": epochs,
                   "visits_per_epoch": visits_per_epoch, "positive_share": positive_share,
                   "positive_definition": "any observed distal LAD/LCX/PDA/posterolateral stenosis>0 in TRAIN labels only",
                   "sampling": "exact per-epoch positive/other quotas, with replacement, shuffled before training",
                   "seed": seed, "positive_pool": len(pos), "other_pool": len(neg),
                   "population_sha256": population_fingerprint(population, groups)}
    if post_share:
        declaration.update(post_share=post_share, post_visits_per_epoch=npost, post_pool=int(post_ids.sum()),
                           visits_per_epoch=visits_per_epoch+npost)
    if npp:
        declaration.update(postpci_share=postpci_share, postpci_visits_per_epoch=npp, postpci_pool=len(pp_pool),
                           visits_per_epoch=visits_per_epoch+npost+npp)
    if nslow:
        declaration.update(timi_slow_share=float(timi_slow_share), timi_slow_visits_per_epoch=nslow, timi_slow_pool=len(slow_pool),
                           timi_slow_definition="main TRAIN rows with any imaged TIMI 1-2 vessel (timi_flow_v1 stage 0 labels)",
                           visits_per_epoch=declaration["visits_per_epoch"]+nslow)
    occ_w = None
    if occluded_oversample != 1.0:  # v19 D
        sev = rows[[f"{g}_stenosis" for g in groups if f"{g}_stenosis" in rows]]
        occ = sev.ge(99).any(axis=1).to_numpy()
        occ_w = dict(zip(rows.uid.astype(str), np.where(occ, float(occluded_oversample), 1.0)))
        declaration.update(occluded_oversample=float(occluded_oversample), occluded_definition="any segment label >= 99% (TRAIN labels, main rows)",
                           occluded_main_rows=int(occ.sum()))

    def draw(rng, pool, n):
        if occ_w is None:
            return rng.choice(pool, n, replace=True)
        w = np.array([occ_w[str(u)] for u in pool]); return rng.choice(pool, n, replace=True, p=w/w.sum())
    if positive_segments:
        declaration.update(positive_definition="segment-balanced: uniform segment from positive_segments, then a study "
                           "with stenosis>0 in that segment (TRAIN labels only)", positive_segments=list(positive_segments))
    path = Path(path)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["declaration"] != declaration:
            raise ValueError("Existing sampled study plan has different data/configuration; never silently resample")
        actual = {k:v for k,v in saved.items() if k != "plan_sha256"}
        if saved.get("plan_sha256") != json_fingerprint(actual):
            raise ValueError("Stored sampled study order fails its content fingerprint")
        pools, positive_ids = set(population.uid.astype(str)), set(pos)
        if len(saved["study_uids_by_epoch"]) != epochs or any(
            len(epoch) != visits_per_epoch+npost+npp+nslow or not set(epoch).issubset(pools)
            or not (npos <= sum(uid in positive_ids for uid in epoch) <= npos+nslow) for epoch in saved["study_uids_by_epoch"]
        ):
            raise ValueError("Stored study order contradicts its population/epoch quotas")
        return saved
    rng = np.random.default_rng(seed)
    visits = []
    for _ in range(epochs):
        if positive_segments:
            per = {g: rows.uid[rows[f"{g}_stenosis"].gt(0)].astype(str).to_numpy() for g in positive_segments}
            if occ_w is None:
                drawn = np.array([rng.choice(per[g]) for g in rng.choice(list(positive_segments), npos)], dtype=object)
            else:
                drawn = np.array([draw(rng, per[g], 1)[0] for g in rng.choice(list(positive_segments), npos)], dtype=object)
        else:
            drawn = draw(rng, pos, npos)
        chosen = np.r_[drawn, draw(rng, neg, visits_per_epoch-npos)]
        if npost:
            chosen = np.r_[chosen, rng.choice(extra_pool, npost, replace=True)]
        if npp:
            chosen = np.r_[chosen, rng.choice(pp_pool, npp, replace=True)]
        if nslow:
            chosen = np.r_[chosen, rng.choice(slow_pool, nslow, replace=True)]
        rng.shuffle(chosen)
        visits.append(chosen.tolist())
    saved = {"declaration": declaration, "study_uids_by_epoch": visits}
    saved["plan_sha256"] = json_fingerprint(saved)
    write_json_atomic(path, saved)
    return saved


def capture_rng(device, mask_generator):
    state = {"torch_cpu": torch.get_rng_state(), "numpy_legacy": np.random.get_state(),
             "python": random.getstate(), "mask_generator": mask_generator.bit_generator.state}
    if str(device).startswith("cuda"):
        state["torch_cuda_selected"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state, device, mask_generator):
    torch.set_rng_state(state["torch_cpu"])
    np.random.set_state(state["numpy_legacy"])
    random.setstate(state["python"])
    mask_generator.bit_generator.state = state["mask_generator"]
    if "torch_cuda_selected" in state:
        torch.cuda.set_rng_state(state["torch_cuda_selected"], device)


class AtomicTrainingState:
    """Two rotating states and an atomic pointer; a failed save keeps the old state.

    States are committed only after all retained study graphs have been freed
    and the optimizer's study accumulation is complete. Model, optimizer, RNG,
    data/config/source bindings and exact next study position are kept together.
    """
    def __init__(self, directory, bindings):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.pointer = self.directory/"resume_state.json"
        self.bindings = bindings
        self.binding_sha = json_fingerprint(bindings)

    def save(self, model, optimizer, progress, *, device, mask_generator, wandb_run_id=None):
        if progress.get("pending_graphs", 0) or progress.get("optimizer_accumulated_studies", 0):
            raise ValueError("Resume states require a complete optimizer boundary with no retained graphs")
        old = json.loads(self.pointer.read_text()) if self.pointer.exists() else None
        sequence = old["sequence"]+1 if old else 0
        path = self.directory/f"resume_state_{sequence % 2}.pt"
        temporary = path.with_suffix(".pt.tmp")
        payload = {"schema": "deepcoro.training_state.v1", "sequence": sequence,
                   "bindings": self.bindings, "bindings_sha256": self.binding_sha,
                   "model": {k:v.detach().cpu() for k,v in model.state_dict().items()},
                   "optimizer": optimizer.state_dict(), "rng": capture_rng(device, mask_generator),
                   "progress": progress, "wandb_run_id": wandb_run_id}
        torch.save(payload, temporary)
        temporary.replace(path)
        pointer = {"state": "committed", "sequence": sequence, "file": path.name,
                   "sha256": sha256_file(path), "bindings_sha256": self.binding_sha,
                   "epoch": progress["epoch"], "next_study": progress["next_study"], "phase": progress["phase"]}
        write_json_atomic(self.pointer, pointer)
        return pointer

    def read(self):
        pointer = json.loads(self.pointer.read_text())
        if pointer["bindings_sha256"] != self.binding_sha:
            raise ValueError("Resume data/config/source bindings differ from the committed run")
        path = self.directory/pointer["file"]
        if sha256_file(path) != pointer["sha256"]:
            raise ValueError("Committed training-state bytes do not match their atomic pointer")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["sequence"] != pointer["sequence"] or payload["bindings"] != self.bindings:
            raise ValueError("Resume state and pointer metadata disagree")
        return payload

    def restore(self, payload, model, optimizer, *, device, mask_generator):
        if payload["bindings_sha256"] != self.binding_sha:
            raise ValueError("Cannot restore a state from another frozen run")
        model.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        restore_rng(payload["rng"], device, mask_generator)
        return payload["progress"]
