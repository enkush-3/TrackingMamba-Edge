"""Device selection, VRAM, logging and compatibility across PyTorch versions."""

import contextlib
import inspect
import logging
from pathlib import Path
from typing import Any, Union

import torch

# Preserve imports from the earlier runtime module.
from trackingmamba.exp.acceleration.precision import (
    GPUInfo as GPUInfo,
    RuntimePolicy,
    apply_runtime_policy as apply_runtime_policy,
    get_gpu_info as get_gpu_info,
    resolve_runtime_policy as resolve_runtime_policy,
)

_BYTES_PER_MB = 1024.0 * 1024.0


def configure_logging(level: str = "INFO") -> None:
    """Configure timestamped root console logging for CLI and library output."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger()
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        root.addHandler(handler)
    root.setLevel(numeric_level)


def select_device(requested: str = "auto") -> torch.device:
    """Resolve the compute device from 'auto', 'cpu', or 'cuda[:idx]'."""
    normalized = requested.strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cpu":
        return torch.device("cpu")
    if normalized.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested CUDA device '{requested}', but CUDA is unavailable.")
        return torch.device(normalized)
    raise ValueError(f"Unsupported device specification: '{requested}'")


def get_vram_mb(device: torch.device) -> float:
    """Return currently allocated CUDA memory in MiB (0.0 on CPU)."""
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.memory_allocated(device) / _BYTES_PER_MB)


def get_peak_vram_mb(device: torch.device) -> float:
    """Return peak allocated CUDA memory in MiB (0.0 on CPU)."""
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device) / _BYTES_PER_MB)


def reset_peak_vram(device: torch.device) -> None:
    """Reset PyTorch CUDA peak memory tracking counters."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def safe_torch_load(
    path: Union[str, Path],
    map_location: Any = "cpu",
    pickle_module: Any = None,
) -> Any:
    """Load checkpoints cleanly across PyTorch 2.1–2.7+ (explicitly passing weights_only=False)."""
    kwargs: dict[str, Any] = {"map_location": map_location}
    if pickle_module is not None:
        kwargs["pickle_module"] = pickle_module
    if "weights_only" in inspect.signature(torch.load).parameters:
        kwargs["weights_only"] = False
    return torch.load(path, **kwargs)


def amp_autocast(device: torch.device, policy: RuntimePolicy):
    """Cross-version CUDA AMP autocast context manager (PyTorch 2.1 and 2.4–2.7+)."""
    if device.type == "cuda" and policy.use_amp:
        if hasattr(torch.amp, "autocast"):
            return torch.amp.autocast(device_type="cuda", dtype=policy.dtype)
        return torch.cuda.amp.autocast(enabled=True, dtype=policy.dtype)
    return contextlib.nullcontext()


def make_grad_scaler(enabled: bool):
    """Cross-version CUDA GradScaler factory (PyTorch 2.1 vs 2.4–2.7+)."""
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)
