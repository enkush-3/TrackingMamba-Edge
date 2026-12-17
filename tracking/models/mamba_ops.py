"""Self-contained BiMamba v2 & cross-version Mamba ops (mamba-ssm 1.x/2.x, PyTorch 2.1–2.7+).

Decouples TrackingMamba-Edge from the legacy Vim `mamba-1p1p1` fork while preserving 100%
strict checkpoint compatibility (`TrackingMamba_ep0297.pth.tar`, `vim_t_midclstok_ft_78p3acc.pth`),
CUDA Graph capture safety, and the delta_t selectivity sensor.
"""

import logging
import math
import os
import re
from typing import Callable, Optional

from einops import rearrange, repeat
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Cross-version Triton RMSNorm / LayerNorm imports (mamba-ssm 2.x -> 1.x -> None)
try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm, layer_norm_fn, rms_norm_fn  # mamba-ssm >= 2.x
except ImportError:
    try:
        from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn  # mamba-ssm 1.x
    except ImportError:
        RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None

# Official high-level selective scan & causal_conv1d APIs (mamba-ssm 1.x & 2.x)
try:
    import mamba_ssm as _mamba_ssm_pkg
    from mamba_ssm.ops.selective_scan_interface import mamba_inner_fn, selective_scan_fn
except ImportError:
    _mamba_ssm_pkg = None
    mamba_inner_fn = None
    selective_scan_fn = None

try:
    import causal_conv1d as _causal_conv1d_pkg
    from causal_conv1d import causal_conv1d_fn
except ImportError:
    _causal_conv1d_pkg = None
    causal_conv1d_fn = None

try:
    import causal_conv1d_cuda
except ImportError:
    causal_conv1d_cuda = None

try:
    import selective_scan_cuda
except ImportError:
    selective_scan_cuda = None

DtHook = Callable[[Optional[int], torch.Tensor], None]


def _parse_major_minor(version_str: Optional[str]) -> Optional[tuple[int, int]]:
    if not version_str:
        return None
    match = re.match(r"^(\d+)\.(\d+)", version_str.strip())
    return (int(match.group(1)), int(match.group(2))) if match else None


def _detect_legacy_fused_support() -> tuple[bool, str]:
    """Detect whether raw causal_conv1d_cuda matches legacy 7-arg signature (without touching GPU)."""
    cc_ver = getattr(_causal_conv1d_pkg, "__version__", "unknown")
    ms_ver = getattr(_mamba_ssm_pkg, "__version__", "unknown")

    if causal_conv1d_cuda is None or selective_scan_cuda is None:
        return False, f"official/fallback (causal-conv1d {cc_ver}, mamba-ssm {ms_ver})"

    cc_mm = _parse_major_minor(cc_ver)
    ms_mm = _parse_major_minor(ms_ver)
    fwd_doc = getattr(getattr(causal_conv1d_cuda, "causal_conv1d_fwd", None), "__doc__", "") or ""

    # causal-conv1d >= 1.5 / 1.7 uses an 8-arg void signature (arg0..arg7 -> None);
    # mamba-ssm >= 2.x also ships official high-level kernels via causal_conv1d_fn + selective_scan_fn.
    is_modern_cc = (cc_mm is not None and cc_mm >= (1, 5)) or ("arg7" in fwd_doc) or ("-> None" in fwd_doc)
    is_modern_ms = ms_mm is not None and ms_mm >= (2, 0)
    if is_modern_cc or is_modern_ms:
        return False, f"official causal_conv1d_fn + selective_scan_fn (causal-conv1d {cc_ver}, mamba-ssm {ms_ver})"

    return True, f"legacy fused causal_conv1d_cuda + selective_scan_cuda (causal-conv1d {cc_ver}, mamba-ssm {ms_ver})"


# Runtime backend state: modern causal-conv1d >= 1.5/1.7 & mamba-ssm >= 2.x go straight to official APIs.
_LEGACY_FUSED_SUPPORTED, _BACKEND_DESCRIPTION = _detect_legacy_fused_support()
_FUSED_FAST_PATH_AVAILABLE: bool = _LEGACY_FUSED_SUPPORTED
_BACKEND_OVERRIDE: Optional[str] = None  # None ("auto"), "fused", or "ref"
_BACKEND_LOGGED: bool = False


def is_legacy_fused_supported() -> bool:
    """Return True when installed causal_conv1d / mamba_ssm matches the legacy 7-arg fused C++ ABI."""
    return _LEGACY_FUSED_SUPPORTED


def _log_backend_once() -> None:
    global _BACKEND_LOGGED
    if not _BACKEND_LOGGED:
        _BACKEND_LOGGED = True
        logger.info("Mamba ops backend: %s", _BACKEND_DESCRIPTION)


def _custom_fwd(fn):
    """Cross-version AMP custom_fwd decorator (PyTorch 2.1 vs 2.4+)."""
    if hasattr(torch.amp, "custom_fwd"):
        return torch.amp.custom_fwd(device_type="cuda")(fn)
    return torch.cuda.amp.custom_fwd(fn)


def _custom_bwd(fn):
    """Cross-version AMP custom_bwd decorator (PyTorch 2.1 vs 2.4+)."""
    if hasattr(torch.amp, "custom_bwd"):
        return torch.amp.custom_bwd(device_type="cuda")(fn)
    return torch.cuda.amp.custom_bwd(fn)


def _is_cuda_autocast_enabled() -> bool:
    """Return True when CUDA autocast is active on both PyTorch 2.1 and 2.4+."""
    try:
        return bool(torch.is_autocast_enabled("cuda"))
    except TypeError:
        return bool(torch.is_autocast_enabled())


def _get_cuda_autocast_dtype() -> torch.dtype:
    """Return active CUDA autocast dtype on both PyTorch 2.1 and 2.4+."""
    if hasattr(torch, "get_autocast_dtype"):
        try:
            return torch.get_autocast_dtype("cuda")
        except TypeError:
            pass
    return torch.get_autocast_gpu_dtype()


def set_mamba_backend(mode: str = "auto") -> None:
    """Force Mamba inner scan backend for testing ('auto', 'fused', or 'ref')."""
    global _BACKEND_OVERRIDE
    normalized = mode.strip().lower()
    if normalized not in ("auto", "fused", "ref"):
        raise ValueError(f"Unsupported Mamba backend '{mode}'. Expected 'auto', 'fused', or 'ref'.")
    _BACKEND_OVERRIDE = None if normalized == "auto" else normalized


def get_mamba_backend() -> str:
    """Return active Mamba backend policy ('auto', 'fused', or 'ref')."""
    if _BACKEND_OVERRIDE is not None:
        return _BACKEND_OVERRIDE
    env_mode = os.environ.get("TRACKINGMAMBA_MAMBA_BACKEND", "auto").strip().lower()
    if env_mode in ("fused", "ref"):
        return env_mode
    return "auto"


def _should_use_fused(tensor: torch.Tensor, use_ref_path: bool = False) -> bool:
    if use_ref_path or not tensor.is_cuda:
        return False
    mode = get_mamba_backend()
    if mode == "ref":
        return False
    if mode == "fused":
        return causal_conv1d_cuda is not None and selective_scan_cuda is not None
    return _FUSED_FAST_PATH_AVAILABLE


def _disable_fused_fast_path(exc: Exception) -> None:
    global _FUSED_FAST_PATH_AVAILABLE
    if _FUSED_FAST_PATH_AVAILABLE:
        _FUSED_FAST_PATH_AVAILABLE = False
        first_line = str(exc).splitlines()[0].strip() if str(exc) else ""
        logger.warning(
            "Fused causal_conv1d_cuda/selective_scan_cuda fast path raised %s (%s); "
            "switching cleanly to official causal_conv1d_fn + selective_scan_fn path.",
            type(exc).__name__,
            first_line,
        )


class MambaInnerFnNoOutProj(torch.autograd.Function):
    """Vendored Vim fused Mamba inner scan without final output projection."""

    @staticmethod
    @_custom_fwd
    def forward(
        ctx,
        xz,
        conv1d_weight,
        conv1d_bias,
        x_proj_weight,
        delta_proj_weight,
        A,
        B=None,
        C=None,
        D=None,
        delta_bias=None,
        B_proj_bias=None,
        C_proj_bias=None,
        delta_softplus=True,
        checkpoint_lvl=1,
    ):
        assert checkpoint_lvl in (0, 1)
        assert causal_conv1d_cuda is not None and selective_scan_cuda is not None
        seqlen = xz.shape[-1]
        delta_rank = delta_proj_weight.shape[1]
        d_state = A.shape[-1] * (1 if not A.is_complex() else 2)

        if _is_cuda_autocast_enabled():
            amp_dtype = _get_cuda_autocast_dtype()
            x_proj_weight = x_proj_weight.to(dtype=amp_dtype)
            delta_proj_weight = delta_proj_weight.to(dtype=amp_dtype)

        if xz.stride(-1) != 1:
            xz = xz.contiguous()
        conv1d_weight = rearrange(conv1d_weight, "d 1 w -> d w")
        x, z = xz.chunk(2, dim=1)
        conv1d_bias = conv1d_bias.contiguous() if conv1d_bias is not None else None
        conv1d_out = causal_conv1d_cuda.causal_conv1d_fwd(
            x, conv1d_weight, conv1d_bias, None, None, None, True
        )

        x_dbl = F.linear(rearrange(conv1d_out, "b d l -> (b l) d"), x_proj_weight)
        delta = rearrange(delta_proj_weight @ x_dbl[:, :delta_rank].t(), "d (b l) -> b d l", l=seqlen)

        ctx.is_variable_B = B is None
        ctx.is_variable_C = C is None
        ctx.B_proj_bias_is_None = B_proj_bias is None
        ctx.C_proj_bias_is_None = C_proj_bias is None

        if B is None:
            B = x_dbl[:, delta_rank : delta_rank + d_state]
            if B_proj_bias is not None:
                B = B + B_proj_bias.to(dtype=B.dtype)
            if not A.is_complex():
                B = rearrange(B, "(b l) dstate -> b 1 dstate l", l=seqlen).contiguous()
            else:
                B = rearrange(B, "(b l) (dstate two) -> b 1 dstate (l two)", l=seqlen, two=2).contiguous()
        elif B.stride(-1) != 1:
            B = B.contiguous()

        if C is None:
            C = x_dbl[:, -d_state:]
            if C_proj_bias is not None:
                C = C + C_proj_bias.to(dtype=C.dtype)
            if not A.is_complex():
                C = rearrange(C, "(b l) dstate -> b 1 dstate l", l=seqlen).contiguous()
            else:
                C = rearrange(C, "(b l) (dstate two) -> b 1 dstate (l two)", l=seqlen, two=2).contiguous()
        elif C.stride(-1) != 1:
            C = C.contiguous()

        if D is not None:
            D = D.contiguous()

        out, scan_intermediates, out_z = selective_scan_cuda.fwd(
            conv1d_out, delta, A, B, C, D, z, delta_bias, delta_softplus
        )
        ctx.delta_softplus = delta_softplus
        ctx.checkpoint_lvl = checkpoint_lvl
        if checkpoint_lvl >= 1:
            conv1d_out, delta = None, None
        ctx.save_for_backward(
            xz,
            conv1d_weight,
            conv1d_bias,
            x_dbl,
            x_proj_weight,
            delta_proj_weight,
            conv1d_out,
            delta,
            A,
            B,
            C,
            D,
            delta_bias,
            scan_intermediates,
            out,
        )
        return out_z

    @staticmethod
    @_custom_bwd
    def backward(ctx, dout):
        (
            xz,
            conv1d_weight,
            conv1d_bias,
            x_dbl,
            x_proj_weight,
            delta_proj_weight,
            conv1d_out,
            delta,
            A,
            B,
            C,
            D,
            delta_bias,
            scan_intermediates,
            out,
        ) = ctx.saved_tensors
        seqlen = xz.shape[-1]
        delta_rank = delta_proj_weight.shape[1]
        d_state = A.shape[-1] * (1 if not A.is_complex() else 2)
        x, z = xz.chunk(2, dim=1)
        if dout.stride(-1) != 1:
            dout = dout.contiguous()
        if ctx.checkpoint_lvl == 1:
            conv1d_out = causal_conv1d_cuda.causal_conv1d_fwd(
                x, conv1d_weight, conv1d_bias, None, None, None, True
            )
            delta = rearrange(delta_proj_weight @ x_dbl[:, :delta_rank].t(), "d (b l) -> b d l", l=seqlen)

        dxz = torch.empty_like(xz)
        dx, dz = dxz.chunk(2, dim=1)
        dconv1d_out, ddelta, dA, dB, dC, dD, ddelta_bias, dz, _ = selective_scan_cuda.bwd(
            conv1d_out,
            delta,
            A,
            B,
            C,
            D,
            z,
            delta_bias,
            dout,
            scan_intermediates,
            out,
            dz,
            ctx.delta_softplus,
            True,
        )
        dD = dD if D is not None else None
        dx_dbl = torch.empty_like(x_dbl)

        dB_proj_bias = None
        if ctx.is_variable_B:
            if not A.is_complex():
                dB = rearrange(dB, "b 1 dstate l -> (b l) dstate").contiguous()
            else:
                dB = rearrange(dB, "b 1 dstate (l two) -> (b l) (dstate two)", two=2).contiguous()
            dB_proj_bias = dB.sum(0) if not ctx.B_proj_bias_is_None else None
            dx_dbl[:, delta_rank : delta_rank + d_state] = dB
            dB = None

        dC_proj_bias = None
        if ctx.is_variable_C:
            if not A.is_complex():
                dC = rearrange(dC, "b 1 dstate l -> (b l) dstate").contiguous()
            else:
                dC = rearrange(dC, "b 1 dstate (l two) -> (b l) (dstate two)", two=2).contiguous()
            dC_proj_bias = dC.sum(0) if not ctx.C_proj_bias_is_None else None
            dx_dbl[:, -d_state:] = dC
            dC = None

        ddelta = rearrange(ddelta, "b d l -> d (b l)")
        ddelta_proj_weight = torch.einsum("dB,Br->dr", ddelta, x_dbl[:, :delta_rank])
        dx_dbl[:, :delta_rank] = torch.einsum("dB,dr->Br", ddelta, delta_proj_weight)
        dconv1d_out = rearrange(dconv1d_out, "b d l -> d (b l)")
        dx_proj_weight = torch.einsum("Br,Bd->rd", dx_dbl, rearrange(conv1d_out, "b d l -> (b l) d"))
        dconv1d_out = torch.addmm(dconv1d_out, x_proj_weight.t(), dx_dbl.t(), out=dconv1d_out)
        dconv1d_out = rearrange(dconv1d_out, "d (b l) -> b d l", b=x.shape[0], l=x.shape[-1])

        dx, dconv1d_weight, dconv1d_bias, *_ = causal_conv1d_cuda.causal_conv1d_bwd(
            x, conv1d_weight, conv1d_bias, dconv1d_out, None, None, None, dx, False, True
        )
        dconv1d_bias = dconv1d_bias if conv1d_bias is not None else None
        dconv1d_weight = rearrange(dconv1d_weight, "d w -> d 1 w")
        return (
            dxz,
            dconv1d_weight,
            dconv1d_bias,
            dx_proj_weight,
            ddelta_proj_weight,
            dA,
            dB,
            dC,
            dD,
            ddelta_bias if delta_bias is not None else None,
            dB_proj_bias,
            dC_proj_bias,
            None,
            None,
        )


def _selective_scan_pure_pytorch(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    delta_bias: Optional[torch.Tensor] = None,
    delta_softplus: bool = True,
) -> torch.Tensor:
    """CPU / fallback pure-PyTorch selective scan (used only when selective_scan_fn is unavailable)."""
    dtype_in = u.dtype
    u_f = u.float()
    delta_f = delta.float()
    if delta_bias is not None:
        delta_f = delta_f + delta_bias[..., None].float()
    if delta_softplus:
        delta_f = F.softplus(delta_f)
    batch, dim, dstate = u_f.shape[0], A.shape[0], A.shape[1]
    B_f = B.float()
    C_f = C.float()
    state = A.new_zeros((batch, dim, dstate), dtype=torch.float32)
    delta_a = torch.exp(torch.einsum("bdl,dn->bdln", delta_f, A.float()))
    delta_b_u = torch.einsum("bdl,bnl,bdl->bdln", delta_f, B_f, u_f)
    ys = []
    for t in range(u_f.shape[2]):
        state = delta_a[:, :, t] * state + delta_b_u[:, :, t]
        ys.append(torch.einsum("bdn,bn->bd", state, C_f[:, :, t]))
    y = torch.stack(ys, dim=2)
    out = y if D is None else y + u_f * rearrange(D.float(), "d -> d 1")
    if z is not None:
        out = out * F.silu(z.float())
    return out.to(dtype=dtype_in)


def _mamba_inner_ref_no_out_proj(
    xz: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv1d_bias: Optional[torch.Tensor],
    x_proj_weight: torch.Tensor,
    delta_proj_weight: torch.Tensor,
    A: torch.Tensor,
    B: Optional[torch.Tensor] = None,
    C: Optional[torch.Tensor] = None,
    D: Optional[torch.Tensor] = None,
    delta_bias: Optional[torch.Tensor] = None,
    B_proj_bias: Optional[torch.Tensor] = None,
    C_proj_bias: Optional[torch.Tensor] = None,
    delta_softplus: bool = True,
) -> torch.Tensor:
    """Official high-level API path using `causal_conv1d_fn` + `selective_scan_fn` (mamba-ssm 1.x/2.x)."""
    seqlen = xz.shape[-1]
    delta_rank = delta_proj_weight.shape[1]
    d_state = A.shape[-1] * (1 if not A.is_complex() else 2)

    if xz.is_cuda and _is_cuda_autocast_enabled():
        amp_dtype = _get_cuda_autocast_dtype()
        conv_w_cast = conv1d_weight.to(dtype=amp_dtype)
        conv_b_cast = conv1d_bias.to(dtype=amp_dtype) if conv1d_bias is not None else None
        x_proj_weight = x_proj_weight.to(dtype=amp_dtype)
        delta_proj_weight = delta_proj_weight.to(dtype=amp_dtype)
    else:
        conv_w_cast = conv1d_weight
        conv_b_cast = conv1d_bias

    if xz.stride(-1) != 1:
        xz = xz.contiguous()
    x, z = xz.chunk(2, dim=1)

    if causal_conv1d_fn is not None and x.is_cuda:
        x_conv = causal_conv1d_fn(
            x.contiguous(),
            rearrange(conv_w_cast, "d 1 w -> d w"),
            conv_b_cast,
            activation="silu",
        )
    else:
        d_conv = conv_w_cast.shape[-1]
        x_conv = F.silu(
            F.conv1d(x, conv_w_cast, conv_b_cast, padding=d_conv - 1, groups=x.shape[1])[..., :seqlen]
        )

    x_dbl = F.linear(rearrange(x_conv, "b d l -> (b l) d"), x_proj_weight)
    delta = rearrange(delta_proj_weight @ x_dbl[:, :delta_rank].t(), "d (b l) -> b d l", l=seqlen)

    if B is None:
        B = x_dbl[:, delta_rank : delta_rank + d_state]
        if B_proj_bias is not None:
            B = B + B_proj_bias.to(dtype=B.dtype)
        if not A.is_complex():
            B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        else:
            B = rearrange(B, "(b l) (dstate two) -> b dstate (l two)", l=seqlen, two=2).contiguous()

    if C is None:
        C = x_dbl[:, -d_state:]
        if C_proj_bias is not None:
            C = C + C_proj_bias.to(dtype=C.dtype)
        if not A.is_complex():
            C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        else:
            C = rearrange(C, "(b l) (dstate two) -> b dstate (l two)", l=seqlen, two=2).contiguous()

    if selective_scan_fn is not None and x_conv.is_cuda:
        return selective_scan_fn(
            x_conv,
            delta,
            A,
            B,
            C,
            D,
            z=z,
            delta_bias=delta_bias,
            delta_softplus=delta_softplus,
            return_last_state=False,
        )
    return _selective_scan_pure_pytorch(
        x_conv,
        delta,
        A,
        B,
        C,
        D=D,
        z=z,
        delta_bias=delta_bias,
        delta_softplus=delta_softplus,
    )


def mamba_inner_fn_no_out_proj(
    xz: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv1d_bias: Optional[torch.Tensor],
    x_proj_weight: torch.Tensor,
    delta_proj_weight: torch.Tensor,
    A: torch.Tensor,
    B: Optional[torch.Tensor] = None,
    C: Optional[torch.Tensor] = None,
    D: Optional[torch.Tensor] = None,
    delta_bias: Optional[torch.Tensor] = None,
    B_proj_bias: Optional[torch.Tensor] = None,
    C_proj_bias: Optional[torch.Tensor] = None,
    delta_softplus: bool = True,
    checkpoint_lvl: int = 1,
    use_ref_path: bool = False,
) -> torch.Tensor:
    """Run fused Vim Mamba inner scan with automatic fallback to official `selective_scan_fn`."""
    if _should_use_fused(xz, use_ref_path=use_ref_path):
        try:
            return MambaInnerFnNoOutProj.apply(
                xz,
                conv1d_weight,
                conv1d_bias,
                x_proj_weight,
                delta_proj_weight,
                A,
                B,
                C,
                D,
                delta_bias,
                B_proj_bias,
                C_proj_bias,
                delta_softplus,
                checkpoint_lvl,
            )
        except TypeError as exc:
            _disable_fused_fast_path(exc)

    return _mamba_inner_ref_no_out_proj(
        xz,
        conv1d_weight,
        conv1d_bias,
        x_proj_weight,
        delta_proj_weight,
        A,
        B=B,
        C=C,
        D=D,
        delta_bias=delta_bias,
        B_proj_bias=B_proj_bias,
        C_proj_bias=C_proj_bias,
        delta_softplus=delta_softplus,
    )


class Mamba(nn.Module):
    """Vendored Bidirectional Mamba SSM mixer matching TrackingMamba checkpoints strictly."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: int | str = "auto",
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init: str = "random",
        dt_scale: float = 1.0,
        dt_init_floor: float = 1e-4,
        conv_bias: bool = True,
        bias: bool = False,
        use_fast_path: bool = True,
        layer_idx: Optional[int] = None,
        device=None,
        dtype=None,
        bimamba_type: str = "none",
        if_divide_out: bool = False,
        if_devide_out: Optional[bool] = None,
        init_layer_scale: Optional[float] = None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        _log_backend_once()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else int(dt_rank)
        self.use_fast_path = use_fast_path
        self.layer_idx = layer_idx
        self.bimamba_type = bimamba_type
        divide_flag = bool(if_devide_out) if if_devide_out is not None else bool(if_divide_out)
        self.if_divide_out = divide_flag
        self.if_devide_out = divide_flag
        self.dt_hook: Optional[DtHook] = None

        self.init_layer_scale = init_layer_scale
        if init_layer_scale is not None:
            self.gamma = nn.Parameter(
                init_layer_scale * torch.ones((d_model,), **factory_kwargs),
                requires_grad=True,
            )

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            **factory_kwargs,
        )
        self.activation = "silu"
        self.act = nn.SiLU()

        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)

        dt_init_std = self.dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError(f"Unsupported dt_init: {dt_init}")

        dt = torch.exp(
            torch.rand(self.d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True

        a_init = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner,
        ).contiguous()
        self.A_log = nn.Parameter(torch.log(a_init))
        self.A_log._no_weight_decay = True

        self.D = nn.Parameter(torch.ones(self.d_inner, device=device))
        self.D._no_weight_decay = True

        if bimamba_type in ("v1", "v2"):
            a_b = repeat(
                torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
                "n -> d n",
                d=self.d_inner,
            ).contiguous()
            self.A_b_log = nn.Parameter(torch.log(a_b))
            self.A_b_log._no_weight_decay = True

        if bimamba_type == "v2":
            self.conv1d_b = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
                **factory_kwargs,
            )
            self.x_proj_b = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs)
            self.dt_proj_b = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)
            self.D_b = nn.Parameter(torch.ones(self.d_inner, device=device))
            self.D_b._no_weight_decay = True

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

    def register_dt_hook(self, hook: Optional[DtHook]) -> None:
        """Attach or clear a read-only callback invoked with (layer_idx, dt) on slow-path scans."""
        self.dt_hook = hook

    def _run_branch_fast(
        self,
        xz: torch.Tensor,
        conv1d: nn.Conv1d,
        x_proj: nn.Linear,
        dt_proj: nn.Linear,
        a_mat: torch.Tensor,
        d_vec: torch.Tensor,
    ) -> torch.Tensor:
        return mamba_inner_fn_no_out_proj(
            xz,
            conv1d.weight,
            conv1d.bias,
            x_proj.weight,
            dt_proj.weight,
            a_mat,
            None,
            None,
            d_vec.float(),
            delta_bias=dt_proj.bias.float(),
            delta_softplus=True,
        )

    def _run_branch_with_dt(
        self,
        xz_in: torch.Tensor,
        conv1d: nn.Conv1d,
        x_proj: nn.Linear,
        dt_proj: nn.Linear,
        a_log: torch.Tensor,
        d_vec: torch.Tensor,
        seqlen: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one scan direction and return (out_z, dt_eff) with zero CPU sync (CUDA-Graph-safe)."""
        if xz_in.stride(-1) != 1:
            xz_in = xz_in.contiguous()
        x, z = xz_in.chunk(2, dim=1)

        conv_w_orig = conv1d.weight
        conv_b_orig = conv1d.bias
        x_proj_w = x_proj.weight
        dt_proj_w = dt_proj.weight
        if xz_in.is_cuda and _is_cuda_autocast_enabled():
            amp_dtype = _get_cuda_autocast_dtype()
            conv_w_orig = conv_w_orig.to(dtype=amp_dtype)
            conv_b_orig = conv_b_orig.to(dtype=amp_dtype) if conv_b_orig is not None else None
            x_proj_w = x_proj_w.to(dtype=amp_dtype)
            dt_proj_w = dt_proj_w.to(dtype=amp_dtype)

        a_mat = -torch.exp(a_log.float())

        if _should_use_fused(xz_in):
            try:
                conv_w = rearrange(conv_w_orig, "d 1 w -> d w")
                conv_b = conv_b_orig.contiguous() if conv_b_orig is not None else None
                conv_out = causal_conv1d_cuda.causal_conv1d_fwd(x, conv_w, conv_b, None, None, None, True)
                x_dbl = F.linear(rearrange(conv_out, "b d l -> (b l) d"), x_proj_w)
                delta = rearrange(dt_proj_w @ x_dbl[:, : self.dt_rank].t(), "d (b l) -> b d l", l=seqlen)
                b_mat = rearrange(
                    x_dbl[:, self.dt_rank : self.dt_rank + self.d_state],
                    "(b l) s -> b 1 s l",
                    l=seqlen,
                ).contiguous()
                c_mat = rearrange(x_dbl[:, -self.d_state :], "(b l) s -> b 1 s l", l=seqlen).contiguous()
                _, _, out_z = selective_scan_cuda.fwd(
                    conv_out,
                    delta,
                    a_mat,
                    b_mat,
                    c_mat,
                    d_vec.float().contiguous(),
                    z,
                    dt_proj.bias.float(),
                    True,
                )
                dt_eff = F.softplus(delta.float() + dt_proj.bias.float().view(1, -1, 1))
                return out_z, dt_eff
            except TypeError as exc:
                _disable_fused_fast_path(exc)

        # Official cross-version API path (causal_conv1d_fn + selective_scan_fn) or CPU fallback
        if causal_conv1d_fn is not None and x.is_cuda:
            conv_out = causal_conv1d_fn(
                x.contiguous(),
                rearrange(conv_w_orig, "d 1 w -> d w"),
                conv_b_orig,
                activation="silu",
            )
        else:
            conv_out = self.act(conv1d(x)[..., :seqlen])

        x_dbl = F.linear(rearrange(conv_out, "b d l -> (b l) d"), x_proj_w)
        delta_in, b_mat, c_mat = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = rearrange(dt_proj_w @ delta_in.t(), "d (b l) -> b d l", l=seqlen)
        b_mat = rearrange(b_mat, "(b l) s -> b s l", l=seqlen).contiguous()
        c_mat = rearrange(c_mat, "(b l) s -> b s l", l=seqlen).contiguous()

        if selective_scan_fn is not None and conv_out.is_cuda:
            out_z = selective_scan_fn(
                conv_out,
                delta,
                a_mat,
                b_mat,
                c_mat,
                d_vec.float(),
                z=z,
                delta_bias=dt_proj.bias.float(),
                delta_softplus=True,
                return_last_state=False,
            )
        else:
            out_z = _selective_scan_pure_pytorch(
                conv_out,
                delta,
                a_mat,
                b_mat,
                c_mat,
                D=d_vec.float(),
                z=z,
                delta_bias=dt_proj.bias.float(),
                delta_softplus=True,
            )

        dt_eff = F.softplus(delta.float() + dt_proj.bias.float().view(1, -1, 1))
        return out_z, dt_eff

    def forward_with_dt(
        self,
        hidden_states: torch.Tensor,
        token_slice: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """CUDA-Graph-safe forward returning (output, dt_stats=[dt_mean, dt_std]) on GPU."""
        _, seqlen, _ = hidden_states.shape
        xz = rearrange(
            self.in_proj.weight @ rearrange(hidden_states, "b l d -> d (b l)"),
            "d (b l) -> b d l",
            l=seqlen,
        )
        if self.in_proj.bias is not None:
            xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")

        if self.bimamba_type == "v2":
            out_f, dt_f = self._run_branch_with_dt(
                xz, self.conv1d, self.x_proj, self.dt_proj, self.A_log, self.D, seqlen
            )
            out_b, dt_b = self._run_branch_with_dt(
                xz.flip([-1]), self.conv1d_b, self.x_proj_b, self.dt_proj_b, self.A_b_log, self.D_b, seqlen
            )
            scale = 0.5 if self.if_divide_out else 1.0
            out = F.linear(
                rearrange(out_f + out_b.flip([-1]), "b d l -> b l d") * scale,
                self.out_proj.weight,
                self.out_proj.bias,
            )
            dt_comb = 0.5 * (dt_f + dt_b.flip([-1]))
        elif self.bimamba_type == "v1":
            out_f, dt_f = self._run_branch_with_dt(
                xz, self.conv1d, self.x_proj, self.dt_proj, self.A_log, self.D, seqlen
            )
            out_b, dt_b = self._run_branch_with_dt(
                xz.flip([-1]), self.conv1d, self.x_proj, self.dt_proj, self.A_b_log, self.D, seqlen
            )
            scale = 0.5 if self.if_divide_out else 1.0
            out = F.linear(
                rearrange(out_f + out_b.flip([-1]), "b d l -> b l d") * scale,
                self.out_proj.weight,
                self.out_proj.bias,
            )
            dt_comb = 0.5 * (dt_f + dt_b.flip([-1]))
        else:
            out_f, dt_comb = self._run_branch_with_dt(
                xz, self.conv1d, self.x_proj, self.dt_proj, self.A_log, self.D, seqlen
            )
            out = F.linear(rearrange(out_f, "b d l -> b l d"), self.out_proj.weight, self.out_proj.bias)

        if self.init_layer_scale is not None:
            out = out * self.gamma

        dt_view = dt_comb[:, :, -token_slice:] if token_slice is not None else dt_comb
        dt_stats = torch.stack((dt_view.mean(), dt_view.std(unbiased=False)))
        return out, dt_stats

    def forward(self, hidden_states: torch.Tensor, inference_params=None) -> torch.Tensor:
        _, seqlen, _ = hidden_states.shape

        xz = rearrange(
            self.in_proj.weight @ rearrange(hidden_states, "b l d -> d (b l)"),
            "d (b l) -> b d l",
            l=seqlen,
        )
        if self.in_proj.bias is not None:
            xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")

        a_mat = -torch.exp(self.A_log.float())

        if self.use_fast_path and inference_params is None and self.dt_hook is None:
            if self.bimamba_type == "v1":
                a_b = -torch.exp(self.A_b_log.float())
                out_f = self._run_branch_fast(xz, self.conv1d, self.x_proj, self.dt_proj, a_mat, self.D)
                out_b = self._run_branch_fast(xz.flip([-1]), self.conv1d, self.x_proj, self.dt_proj, a_b, self.D)
                scale = 0.5 if self.if_divide_out else 1.0
                out = F.linear(
                    rearrange(out_f + out_b.flip([-1]), "b d l -> b l d") * scale,
                    self.out_proj.weight,
                    self.out_proj.bias,
                )
            elif self.bimamba_type == "v2":
                a_b = -torch.exp(self.A_b_log.float())
                out_f = self._run_branch_fast(xz, self.conv1d, self.x_proj, self.dt_proj, a_mat, self.D)
                out_b = self._run_branch_fast(
                    xz.flip([-1]), self.conv1d_b, self.x_proj_b, self.dt_proj_b, a_b, self.D_b
                )
                scale = 0.5 if self.if_divide_out else 1.0
                out = F.linear(
                    rearrange(out_f + out_b.flip([-1]), "b d l -> b l d") * scale,
                    self.out_proj.weight,
                    self.out_proj.bias,
                )
            elif mamba_inner_fn is not None and _should_use_fused(xz):
                out = mamba_inner_fn(
                    xz,
                    self.conv1d.weight,
                    self.conv1d.bias,
                    self.x_proj.weight,
                    self.dt_proj.weight,
                    self.out_proj.weight,
                    self.out_proj.bias,
                    a_mat,
                    None,
                    None,
                    self.D.float(),
                    delta_bias=self.dt_proj.bias.float(),
                    delta_softplus=True,
                )
            else:
                out_f = self._run_branch_fast(xz, self.conv1d, self.x_proj, self.dt_proj, a_mat, self.D)
                out = F.linear(rearrange(out_f, "b d l -> b l d"), self.out_proj.weight, self.out_proj.bias)
        else:
            x, z = xz.chunk(2, dim=1)
            if causal_conv1d_fn is not None and x.is_cuda:
                x = causal_conv1d_fn(
                    x=x.contiguous(),
                    weight=rearrange(self.conv1d.weight, "d 1 w -> d w"),
                    bias=self.conv1d.bias,
                    activation=self.activation,
                )
            else:
                x = self.act(self.conv1d(x)[..., :seqlen])
            x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))
            dt, b_mat, c_mat = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
            dt = self.dt_proj.weight @ dt.t()
            dt = rearrange(dt, "d (b l) -> b d l", l=seqlen)
            if self.dt_hook is not None:
                dt_eff = F.softplus(dt + rearrange(self.dt_proj.bias.float(), "d -> 1 d 1"))
                self.dt_hook(self.layer_idx, dt_eff.detach())
            b_mat = rearrange(b_mat, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
            c_mat = rearrange(c_mat, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
            if selective_scan_fn is not None and x.is_cuda:
                y = selective_scan_fn(
                    x,
                    dt,
                    a_mat,
                    b_mat,
                    c_mat,
                    self.D.float(),
                    z=z,
                    delta_bias=self.dt_proj.bias.float(),
                    delta_softplus=True,
                    return_last_state=False,
                )
            else:
                y = _selective_scan_pure_pytorch(
                    x,
                    dt,
                    a_mat,
                    b_mat,
                    c_mat,
                    D=self.D.float(),
                    z=z,
                    delta_bias=self.dt_proj.bias.float(),
                    delta_softplus=True,
                )
            out = self.out_proj(rearrange(y, "b d l -> b l d"))

        if self.init_layer_scale is not None:
            out = out * self.gamma
        return out
