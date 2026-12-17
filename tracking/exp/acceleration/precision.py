"""Select precision and cuDNN settings from the device capabilities."""

from dataclasses import dataclass
from typing import Optional

import torch

_SM7X_TENSOR_CORE_TAGS = ("RTX", "T4", "V100", "TITAN V", "QUADRO RTX")


@dataclass(frozen=True)
class GPUInfo:
    """Detected compute device metadata."""

    full_name: str
    short_name: str
    capability: Optional[tuple[int, int]]
    is_cuda: bool


@dataclass(frozen=True)
class RuntimePolicy:
    """Hardware-aware precision and cuDNN runtime configuration."""

    dtype: torch.dtype
    precision_label: str
    use_amp: bool
    cudnn_benchmark: bool
    has_tensor_cores: bool
    gpu_name: str
    short_gpu_name: str
    capability: Optional[tuple[int, int]]


def _shorten_gpu_name(name: str) -> str:
    for prefix in ("NVIDIA GeForce ", "NVIDIA ", "GeForce "):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def get_gpu_info(device: torch.device) -> GPUInfo:
    """Return device display name and compute capability."""
    if device.type != "cuda":
        return GPUInfo(full_name="CPU", short_name="CPU", capability=None, is_cuda=False)
    index = device.index if device.index is not None else torch.cuda.current_device()
    full_name = torch.cuda.get_device_name(index)
    capability = torch.cuda.get_device_capability(index)
    return GPUInfo(
        full_name=full_name,
        short_name=_shorten_gpu_name(full_name),
        capability=capability,
        is_cuda=True,
    )


def _detect_tensor_cores(gpu_name: str, capability: tuple[int, int]) -> bool:
    """Check for Tensor Cores even on sm_75 devices that lack them."""
    major, _ = capability
    if major >= 8:
        return True
    if major == 7:
        upper_name = gpu_name.upper()
        return any(tag in upper_name for tag in _SM7X_TENSOR_CORE_TAGS)
    return False


def resolve_runtime_policy(
    device: torch.device,
    requested_precision: str = "auto",
    *,
    _gpu_name_override: Optional[str] = None,
    _capability_override: Optional[tuple[int, int]] = None,
    _bf16_supported_override: Optional[bool] = None,
) -> RuntimePolicy:
    """Resolve precision, AMP, and cuDNN policy safely for the active GPU/CPU."""
    req = requested_precision.strip().lower()
    if req not in ("auto", "fp32", "fp16", "bf16"):
        raise ValueError(f"Unsupported precision '{requested_precision}'. Expected auto|fp32|fp16|bf16.")

    if device.type != "cuda" and _capability_override is None:
        if req in ("fp16", "bf16"):
            raise RuntimeError(f"Precision '{req}' requires a CUDA device, got CPU.")
        return RuntimePolicy(
            dtype=torch.float32,
            precision_label="FP32",
            use_amp=False,
            cudnn_benchmark=False,
            has_tensor_cores=False,
            gpu_name="CPU",
            short_gpu_name="CPU",
            capability=None,
        )

    if _gpu_name_override is not None and _capability_override is not None:
        gpu_name = _gpu_name_override
        capability = _capability_override
    else:
        info = get_gpu_info(device)
        gpu_name = info.full_name
        capability = info.capability or (0, 0)

    short_name = _shorten_gpu_name(gpu_name)
    has_tc = _detect_tensor_cores(gpu_name, capability)
    bf16_ok = (
        _bf16_supported_override
        if _bf16_supported_override is not None
        else (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    )
    major, _ = capability

    if req == "auto":
        if major >= 8:
            dtype = torch.bfloat16 if bf16_ok else torch.float16
            label = "BF16" if bf16_ok else "FP16"
            return RuntimePolicy(
                dtype=dtype,
                precision_label=label,
                use_amp=True,
                cudnn_benchmark=True,
                has_tensor_cores=True,
                gpu_name=gpu_name,
                short_gpu_name=short_name,
                capability=capability,
            )
        if major == 7 and has_tc:
            return RuntimePolicy(
                dtype=torch.float16,
                precision_label="FP16",
                use_amp=True,
                cudnn_benchmark=True,
                has_tensor_cores=True,
                gpu_name=gpu_name,
                short_gpu_name=short_name,
                capability=capability,
            )
        # sm_75 without Tensor Cores (MX450, MX550, GTX 16xx) or major < 7
        return RuntimePolicy(
            dtype=torch.float32,
            precision_label="FP32",
            use_amp=False,
            cudnn_benchmark=False,
            has_tensor_cores=False,
            gpu_name=gpu_name,
            short_gpu_name=short_name,
            capability=capability,
        )

    if req == "fp32":
        return RuntimePolicy(
            dtype=torch.float32,
            precision_label="FP32",
            use_amp=False,
            cudnn_benchmark=has_tc,
            has_tensor_cores=has_tc,
            gpu_name=gpu_name,
            short_gpu_name=short_name,
            capability=capability,
        )
    if req == "fp16":
        return RuntimePolicy(
            dtype=torch.float16,
            precision_label="FP16",
            use_amp=True,
            cudnn_benchmark=has_tc,
            has_tensor_cores=has_tc,
            gpu_name=gpu_name,
            short_gpu_name=short_name,
            capability=capability,
        )
    # req == "bf16"
    if not bf16_ok:
        raise RuntimeError(f"Requested precision 'bf16' is not supported on GPU '{gpu_name}'.")
    return RuntimePolicy(
        dtype=torch.bfloat16,
        precision_label="BF16",
        use_amp=True,
        cudnn_benchmark=has_tc,
        has_tensor_cores=has_tc,
        gpu_name=gpu_name,
        short_gpu_name=short_name,
        capability=capability,
    )


def apply_runtime_policy(policy: RuntimePolicy) -> None:
    """Apply backend cuDNN settings from the resolved runtime policy."""
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = policy.cudnn_benchmark
