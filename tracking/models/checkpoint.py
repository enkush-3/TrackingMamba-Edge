"""Strict model loading and ImageNet positional embedding adaptation."""
from __future__ import annotations

import logging
import math
from pathlib import Path
import pickle
from typing import TYPE_CHECKING, Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from trackingmamba.inference.runtime import safe_torch_load

if TYPE_CHECKING:
    from trackingmamba.models.tracking_mamba import TrackingMamba

logger = logging.getLogger(__name__)


class _LegacyCheckpointStub:
    """Placeholder for legacy PyTracking metadata classes pickled in .pth.tar files."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __setstate__(self, state) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)


class _LegacyCompatUnpickler(pickle.Unpickler):
    """Maps legacy `lib.*` training-metadata classes to harmless stubs during torch.load."""

    def find_class(self, module: str, name: str):
        if module == "lib" or module.startswith("lib."):
            return _LegacyCheckpointStub
        return super().find_class(module, name)


class _LegacyCompatPickleModule:
    Unpickler = _LegacyCompatUnpickler
    load = staticmethod(pickle.load)
    loads = staticmethod(pickle.loads)
    dump = staticmethod(pickle.dump)
    dumps = staticmethod(pickle.dumps)


def load_checkpoint(model: nn.Module, checkpoint_path: Path) -> None:
    """Load checkpoint state_dict with strict=True and clear diagnostics on mismatch."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    try:
        checkpoint = safe_torch_load(checkpoint_path, map_location="cpu")
    except ModuleNotFoundError as exc:
        if exc.name == "lib" or (exc.name is not None and exc.name.startswith("lib.")):
            logger.debug("Using legacy metadata stub unpickler for %s", checkpoint_path.name)
            checkpoint = safe_torch_load(
                checkpoint_path,
                map_location="cpu",
                pickle_module=_LegacyCompatPickleModule,
            )
        else:
            raise
    if isinstance(checkpoint, dict) and "net" in checkpoint:
        state_dict = checkpoint["net"]
    elif isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Strict checkpoint load failed for '{checkpoint_path}'. "
            f"Verify model architecture config matches checkpoint weights. Details: {exc}"
        ) from exc


def interpolate_pos_embed(pos_embed: torch.Tensor, target_grid_size: int) -> tuple[torch.Tensor, int]:
    """Strip optional middle CLS token from 2D pos_embed and bicubic-interpolate to target_grid_size."""
    if pos_embed.ndim != 3 or pos_embed.shape[0] != 1:
        raise ValueError(f"Expected pos_embed shape (1, N, D), got {tuple(pos_embed.shape)}")

    _, num_tokens, embed_dim = pos_embed.shape
    src_grid = math.isqrt(num_tokens)
    if src_grid * src_grid == num_tokens:
        spatial = pos_embed
    else:
        src_grid = math.isqrt(num_tokens - 1)
        if src_grid * src_grid != num_tokens - 1:
            raise ValueError(
                f"Cannot infer square 2D grid from pos_embed length {num_tokens} "
                "(neither G^2 nor G^2 + 1)."
            )
        mid_idx = (num_tokens - 1) // 2
        spatial = torch.cat([pos_embed[:, :mid_idx, :], pos_embed[:, mid_idx + 1:, :]], dim=1)

    orig_dtype = spatial.dtype
    grid_2d = spatial.float().reshape(1, src_grid, src_grid, embed_dim).permute(0, 3, 1, 2)
    if src_grid != target_grid_size:
        grid_2d = F.interpolate(
            grid_2d,
            size=(target_grid_size, target_grid_size),
            mode="bicubic",
            align_corners=False,
        )
    interp = grid_2d.permute(0, 2, 3, 1).reshape(1, target_grid_size * target_grid_size, embed_dim)
    return interp.to(dtype=orig_dtype), src_grid


def load_imagenet_backbone_weights(model: TrackingMamba, checkpoint_path: Path) -> dict[str, Any]:
    """Load ImageNet-pretrained Vim weights into `model.backbone` with 2D bicubic pos_embed interpolation.

    Pretrained files are read strictly read-only. ImageNet classification heads (`head.*`) are skipped.
    """
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Pretrained backbone checkpoint not found: {checkpoint_path}")

    raw_ckpt = safe_torch_load(checkpoint_path, map_location="cpu")
    if isinstance(raw_ckpt, dict) and "model" in raw_ckpt:
        src_state = raw_ckpt["model"]
    elif isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt:
        src_state = raw_ckpt["state_dict"]
    elif isinstance(raw_ckpt, dict):
        src_state = raw_ckpt
    else:
        raise ValueError(f"Unsupported pretrained backbone checkpoint format in {checkpoint_path}")

    backbone_target_keys = set(model.backbone.state_dict().keys())
    mapped_state: dict[str, torch.Tensor] = {}
    skipped_keys: list[str] = []
    pos_src_grid: Optional[int] = None

    for key, tensor in src_state.items():
        clean_key = key[len("backbone."):] if key.startswith("backbone.") else key

        if clean_key == "pos_embed":
            tz_grid = math.isqrt(int(model.backbone.pos_embed_z.shape[1]))
            sx_grid = math.isqrt(int(model.backbone.pos_embed_x.shape[1]))
            pos_z, pos_src_grid = interpolate_pos_embed(tensor, tz_grid)
            pos_x, _ = interpolate_pos_embed(tensor, sx_grid)
            mapped_state["pos_embed_z"] = pos_z
            mapped_state["pos_embed_x"] = pos_x
            continue

        if clean_key.startswith("head.") or clean_key.startswith("fc_norm."):
            skipped_keys.append(key)
            continue

        if clean_key in backbone_target_keys:
            target_shape = tuple(model.backbone.state_dict()[clean_key].shape)
            if tuple(tensor.shape) != target_shape:
                raise RuntimeError(
                    f"Shape mismatch loading '{key}' from {checkpoint_path.name}: "
                    f"ckpt={tuple(tensor.shape)} vs model={target_shape}"
                )
            mapped_state[clean_key] = tensor
        else:
            skipped_keys.append(key)

    load_res = model.backbone.load_state_dict(mapped_state, strict=False)
    if load_res.missing_keys or load_res.unexpected_keys:
        raise RuntimeError(
            f"Backbone pretrained load mismatch for '{checkpoint_path.name}': "
            f"missing={load_res.missing_keys}, unexpected={load_res.unexpected_keys}"
        )

    tz_grid = math.isqrt(int(model.backbone.pos_embed_z.shape[1]))
    sx_grid = math.isqrt(int(model.backbone.pos_embed_x.shape[1]))
    logger.info(
        "Loaded ImageNet backbone weights from %s | loaded=%d tensors | skipped=%s | pos_embed=%s -> z(%dx%d), x(%dx%d)",
        checkpoint_path.name,
        len(mapped_state),
        skipped_keys,
        f"{pos_src_grid}x{pos_src_grid}+midcls" if pos_src_grid is not None else "direct",
        tz_grid,
        tz_grid,
        sx_grid,
        sx_grid,
    )
    return {
        "loaded_tensors": len(mapped_state),
        "skipped_keys": skipped_keys,
        "pos_embed_src_grid": pos_src_grid,
    }
