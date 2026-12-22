"""Architecture-safe helpers for later joint stenosis/pressure adaptation.

These helpers are not used by the frozen v1 physiology experiments. They keep
the selected multi-layer decoder, its intermediate gates, and both task heads
inside one model. A new training protocol must explicitly opt into them.
"""
from __future__ import annotations

from pathlib import Path

import torch

from integrated_model import (
    ALL_SEGMENTS, IntegratedStudyModel, N_FRAMES, PATCH, TUBELET, load_encoder,
)
from integrated_multilayer import BUNDLE_SCHEMA, MultiLayerStudyModel
from physiology_head import PhysiologyHead

PRESSURE_GROUPS = ("left_main", "prox_lad", "mid_lad", "dist_lad", "D1", "D2")


def pressure_model_from_payload(payload, *, device="cpu", train_blocks=0,
                                reset_pressure_head=False, geometry_dim=38,
                                train_severity_heads=False):
    """Load a complete v1/v2 model, then apply an explicit adaptation policy.

    Resetting the pressure head initializes a new trainable head. It never
    imports a separately trained pressure head into a different image trunk.
    Existing pressure weights are preserved for evaluation when reset is false.
    The current image-only geometry provider supports dimensions 0 or 38.
    A saved head alone is not proof of pressure training; a clinical evaluation
    must also bind this checkpoint to its completed training protocol.
    """
    if geometry_dim not in (0, 38):
        raise ValueError("The own-mask geometry provider supports only 0 or 38 features")
    if train_severity_heads and not reset_pressure_head:
        raise ValueError("Trainable severity heads require an explicit pressure adaptation")
    if tuple(payload["groups"]) != ALL_SEGMENTS:
        raise ValueError("Combined pressure/stenosis adaptation requires all 18 segment heads")
    schema = payload.get("bundle_schema")
    state = payload["state_dict"]
    encoder = load_encoder(None, "cpu")
    if schema == BUNDLE_SCHEMA:
        if "block_indices_zero_based" not in payload:
            raise ValueError("A multi-layer bundle must declare its intermediate block order")
        model = MultiLayerStudyModel(
            encoder, payload["groups"], train_blocks, payload["decoder_width"],
            payload["block_indices_zero_based"],
        )
    elif schema is None:
        if any(k.startswith("mask_decoder.intermediate_") for k in state):
            raise ValueError("Multi-layer weights cannot be loaded without their v2 schema")
        model = IntegratedStudyModel(
            encoder, payload["groups"], train_blocks, payload["decoder_width"],
        )
    else:
        raise ValueError(f"Unsupported model bundle schema: {schema}")

    indices = tuple(model.groups.index(g) for g in PRESSURE_GROUPS)
    existing = payload.get("physiology")
    if existing is not None:
        if (tuple(existing["group_indices"]) != indices
                or existing["feature_dim"] != len(indices) * model.enc.embed_dim):
            raise ValueError("Saved pressure-head feature groups disagree with the image model")
        model.physiology_head = PhysiologyHead(**existing)
    model.load_state_dict(state, strict=True)
    if reset_pressure_head:
        config = dict(feature_dim=len(indices) * model.enc.embed_dim,
                      geometry_dim=geometry_dim, group_indices=indices)
        model.physiology_head = PhysiologyHead(**config)
    else:
        if existing is None:
            raise ValueError("Evaluation requires a saved pressure head")
        if existing["geometry_dim"] != geometry_dim:
            raise ValueError("Evaluation geometry dimension differs from the saved pressure head")
        config = dict(existing)

    for name, parameter in model.named_parameters():
        if name.startswith("enc."):
            # The model constructor selected the encoder blocks explicitly.
            continue
        if name.startswith("mask_decoder."):
            parameter.requires_grad_(False)
        elif name.startswith("head."):
            parameter.requires_grad_(train_severity_heads)
        else:
            parameter.requires_grad_(reset_pressure_head)
    if train_blocks:
        model.enc.use_activation_checkpointing = True
    return model.to(device), config


def load_pressure_model(checkpoint, **kwargs):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model, config = pressure_model_from_payload(payload, **kwargs)
    return model, config, payload


def mask_retention_logits(model, images):
    """One auxiliary training call on repeated still images, for v1 or v2.

    Input is (B,1,H,W), not cached tokens. V2 collects its actual intermediate
    features during the same encoder call. This auxiliary training computation
    is recorded separately from the deployment study call budget.
    """
    if images.ndim != 4 or images.shape[1] != 1:
        raise ValueError("ARCADE still images must have shape (B,1,H,W)")
    batch, _, height, width = images.shape
    if height % PATCH or width % PATCH:
        raise ValueError("Still-image dimensions must be multiples of the encoder patch size")
    if getattr(model, "_study_active", False):
        raise RuntimeError("An auxiliary mask call cannot overlap an active study forward")
    frames = images.expand(-1, N_FRAMES, -1, -1)
    grid = (1, height // PATCH, width // PATCH)
    if isinstance(model, MultiLayerStudyModel):
        pyramid = model.encode_features(frames).temporal_mean(N_FRAMES // TUBELET)
        return model.mask_decoder(pyramid.stacked(), images, grid)
    if type(model) is not IntegratedStudyModel:
        raise TypeError("Unsupported integrated model architecture for mask retention")
    tokens = model.encode(frames).reshape(
        batch, N_FRAMES // TUBELET, -1, model.enc.embed_dim,
    ).mean(1)
    return model.mask_decoder(tokens, images, grid)


def save_pressure_bundle(model, path, config, *, lineage, args, **extra):
    """Atomically save both tasks and the exact decoder architecture together.

    Validation metrics and selection state belong to the new caller's protocol;
    this save operation never marks any clinical gate as achieved.
    """
    if model.physiology_head is None or tuple(model.groups) != ALL_SEGMENTS:
        raise ValueError("A combined bundle must contain pressure and all 18 severity heads")
    head = model.physiology_head
    if (config["feature_dim"] != head.feature_dim
            or config["geometry_dim"] != head.geometry_dim
            or tuple(config["group_indices"]) != head.group_indices
            or config.get("hidden_dim", 256) != head.net[1].out_features
            or config.get("dropout", .35) != head.net[3].p):
        raise ValueError("Pressure configuration does not describe the saved head")
    payload = dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                   groups=model.groups, decoder_width=model.mask_decoder.width,
                   physiology=dict(config), lineage=dict(lineage), args=dict(args),
                   target_gates_claimed=False)
    if isinstance(model, MultiLayerStudyModel):
        payload.update(bundle_schema=BUNDLE_SCHEMA,
                       block_indices_zero_based=list(model.block_indices))
    elif type(model) is not IntegratedStudyModel:
        raise TypeError("Unsupported model architecture for a combined bundle")
    reserved = set(payload) | {"bundle_schema", "block_indices_zero_based"}
    if reserved.intersection(extra):
        raise ValueError("Extra metadata cannot override architecture, weights or gate declarations")
    payload.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)

