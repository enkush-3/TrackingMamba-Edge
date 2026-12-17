"""Clean Vision Mamba (Vim) backbone supporting Vim-Small and Vim-Tiny."""

from functools import partial
import math
from typing import Optional, Sequence

import torch
from torch import Tensor
import torch.nn as nn

try:
    from timm.layers import DropPath, lecun_normal_, to_2tuple, trunc_normal_
except ImportError:  # Fallback for older timm versions
    from timm.models.layers import DropPath, lecun_normal_, to_2tuple, trunc_normal_

from trackingmamba.models.mamba_ops import DtHook, Mamba, RMSNorm, layer_norm_fn, rms_norm_fn


class PatchEmbed(nn.Module):
    """2D image to patch embedding projection."""

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        stride: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        norm_layer: Optional[type[nn.Module]] = None,
        flatten: bool = True,
    ) -> None:
        super().__init__()
        img_size_2d = to_2tuple(img_size)
        patch_size_2d = to_2tuple(patch_size)
        self.img_size = img_size_2d
        self.patch_size = patch_size_2d
        self.grid_size = (
            (img_size_2d[0] - patch_size_2d[0]) // stride + 1,
            (img_size_2d[1] - patch_size_2d[1]) // stride + 1,
        )
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.flatten = flatten

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size_2d, stride=stride)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        x = self.proj(x)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)
        return self.norm(x)


class Block(nn.Module):
    """Pre-norm / fused-add-norm residual block wrapping a Mamba mixer."""

    def __init__(
        self,
        dim: int,
        mixer_cls,
        norm_cls=nn.LayerNorm,
        fused_add_norm: bool = False,
        residual_in_fp32: bool = False,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.mixer = mixer_cls(dim)
        self.norm = norm_cls(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        if self.fused_add_norm:
            assert RMSNorm is not None, "RMSNorm import failed"
            assert isinstance(self.norm, (nn.LayerNorm, RMSNorm)), (
                "Only LayerNorm and RMSNorm are supported for fused_add_norm"
            )

    def forward(
        self,
        hidden_states: Tensor,
        residual: Optional[Tensor] = None,
        inference_params=None,
        return_dt_stats: bool = False,
        dt_token_slice: Optional[int] = None,
    ) -> tuple[Tensor, Tensor] | tuple[Tensor, Tensor, Tensor]:
        if not self.fused_add_norm:
            residual = hidden_states if residual is None else residual + self.drop_path(hidden_states)
            hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
            if self.residual_in_fp32:
                residual = residual.to(torch.float32)
        else:
            fused_fn = rms_norm_fn if isinstance(self.norm, RMSNorm) else layer_norm_fn
            src = hidden_states if residual is None else self.drop_path(hidden_states)
            hidden_states, residual = fused_fn(
                src,
                self.norm.weight,
                self.norm.bias,
                residual=residual,
                prenorm=True,
                residual_in_fp32=self.residual_in_fp32,
                eps=self.norm.eps,
            )
        if return_dt_stats:
            hidden_states, dt_stats = self.mixer.forward_with_dt(hidden_states, token_slice=dt_token_slice)
            return hidden_states, residual, dt_stats
        hidden_states = self.mixer(hidden_states, inference_params=inference_params)
        return hidden_states, residual


def create_block(
    d_model: int,
    ssm_cfg: Optional[dict] = None,
    norm_epsilon: float = 1e-5,
    drop_path: float = 0.0,
    rms_norm: bool = False,
    residual_in_fp32: bool = False,
    fused_add_norm: bool = False,
    layer_idx: Optional[int] = None,
    device=None,
    dtype=None,
    if_bimamba: bool = False,
    bimamba_type: str = "none",
    if_devide_out: bool = False,
    init_layer_scale: Optional[float] = None,
) -> Block:
    """Construct a single Mamba encoder block."""
    if if_bimamba:
        bimamba_type = "v1"
    ssm_cfg = {} if ssm_cfg is None else ssm_cfg
    factory_kwargs = {"device": device, "dtype": dtype}
    mixer_cls = partial(
        Mamba,
        layer_idx=layer_idx,
        bimamba_type=bimamba_type,
        if_devide_out=if_devide_out,
        init_layer_scale=init_layer_scale,
        **ssm_cfg,
        **factory_kwargs,
    )
    if rms_norm and RMSNorm is None:
        raise ImportError(
            "mamba-ssm is not installed (RMSNorm unavailable). "
            "Install official causal-conv1d and mamba-ssm wheels first."
        )
    norm_cls = partial(nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon, **factory_kwargs)
    block = Block(
        d_model,
        mixer_cls,
        norm_cls=norm_cls,
        drop_path=drop_path,
        fused_add_norm=fused_add_norm,
        residual_in_fp32=residual_in_fp32,
    )
    block.layer_idx = layer_idx
    return block


def _init_weights(
    module: nn.Module,
    n_layer: int,
    initializer_range: float = 0.02,
    rescale_prenorm_residual: bool = True,
    n_residuals_per_layer: int = 1,
) -> None:
    if isinstance(module, nn.Linear) and module.bias is not None:
        if not getattr(module.bias, "_no_reinit", False):
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=initializer_range)

    if rescale_prenorm_residual:
        for name, param in module.named_parameters():
            if name in ("out_proj.weight", "fc2.weight"):
                nn.init.kaiming_uniform_(param, a=math.sqrt(5))
                with torch.no_grad():
                    param /= math.sqrt(n_residuals_per_layer * n_layer)


def _segm_init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.Conv2d):
        lecun_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)):
        nn.init.zeros_(module.bias)
        nn.init.ones_(module.weight)


class VisionMamba(nn.Module):
    """Single-stream Vision Mamba backbone for joint template-search modeling."""

    def __init__(
        self,
        img_size: int = 256,
        template_size: int = 128,
        patch_size: int = 16,
        stride: int = 16,
        depth: int = 24,
        embed_dim: int = 384,
        channels: int = 3,
        ssm_cfg: Optional[dict] = None,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        norm_epsilon: float = 1e-5,
        rms_norm: bool = True,
        initializer_cfg: Optional[dict] = None,
        fused_add_norm: bool = True,
        residual_in_fp32: bool = True,
        device=None,
        dtype=None,
        final_pool_type: str = "all",
        if_abs_pos_embed: bool = True,
        if_bimamba: bool = False,
        bimamba_type: str = "v2",
        if_cls_token: bool = True,
        if_devide_out: bool = True,
        init_layer_scale: Optional[float] = None,
        use_double_cls_token: bool = False,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.final_pool_type = final_pool_type
        self.if_abs_pos_embed = if_abs_pos_embed
        self.d_model = self.num_features = self.embed_dim = embed_dim

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            stride=stride,
            in_chans=channels,
            embed_dim=embed_dim,
        )

        # Preserve exact parameter registration for strict checkpoint compatibility,
        # while keeping forward_features token concatenation disabled as in TrackingMamba.
        if if_cls_token:
            if use_double_cls_token:
                self.cls_token_head = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
                self.cls_token_tail = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
            else:
                self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))

        if if_abs_pos_embed:
            num_search_tokens = (img_size // stride) ** 2
            num_template_tokens = (template_size // stride) ** 2
            self.pos_embed_x = nn.Parameter(torch.zeros(1, num_search_tokens, self.embed_dim))
            self.pos_embed_z = nn.Parameter(torch.zeros(1, num_template_tokens, self.embed_dim))
            self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        inter_dpr = [0.0] + dpr
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

        self.layers = nn.ModuleList(
            [
                create_block(
                    embed_dim,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    layer_idx=i,
                    if_bimamba=if_bimamba,
                    bimamba_type=bimamba_type,
                    drop_path=inter_dpr[i],
                    if_devide_out=if_devide_out,
                    init_layer_scale=init_layer_scale,
                    **factory_kwargs,
                )
                for i in range(depth)
            ]
        )

        self.norm_f = (nn.LayerNorm if not rms_norm else RMSNorm)(
            embed_dim, eps=norm_epsilon, **factory_kwargs
        )

        self.patch_embed.apply(_segm_init_weights)
        if if_abs_pos_embed:
            trunc_normal_(self.pos_embed_x, std=0.02)
            trunc_normal_(self.pos_embed_z, std=0.02)
        if if_cls_token:
            if use_double_cls_token:
                trunc_normal_(self.cls_token_head, std=0.02)
                trunc_normal_(self.cls_token_tail, std=0.02)
            else:
                trunc_normal_(self.cls_token, std=0.02)

        self.apply(
            partial(
                _init_weights,
                n_layer=depth,
                **(initializer_cfg if initializer_cfg is not None else {}),
            )
        )

    def register_dt_hooks(self, layer_indices: Sequence[int], hook: Optional[DtHook]) -> None:
        """Attach or clear a read-only dt inspection hook on selected Mamba layers."""
        for idx in layer_indices:
            self.layers[idx].mixer.register_dt_hook(hook)

    def encode_template(self, z: Tensor) -> Tensor:
        """Compute static template patch + positional embeddings once at initialization."""
        z_tokens = self.patch_embed(z)
        if self.if_abs_pos_embed:
            z_tokens = z_tokens + self.pos_embed_z
        return z_tokens

    def forward_features_cached(
        self,
        z_tokens: Tensor,
        x: Tensor,
        inference_params=None,
        return_dt_stats: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Encode search image with precomputed template tokens, optionally returning final-layer dt_stats."""
        x_tokens = self.patch_embed(x)
        search_len = x_tokens.shape[1]
        if self.if_abs_pos_embed:
            x_tokens = x_tokens + self.pos_embed_x
            tokens = torch.cat((z_tokens, x_tokens), dim=1)
            tokens = self.pos_drop(tokens)
        else:
            tokens = torch.cat((z_tokens, x_tokens), dim=1)

        residual: Optional[Tensor] = None
        hidden_states = tokens
        dt_stats: Optional[Tensor] = None
        last_idx = len(self.layers) - 1
        for idx, layer in enumerate(self.layers):
            if return_dt_stats and idx == last_idx:
                hidden_states, residual, dt_stats = layer(
                    hidden_states,
                    residual,
                    inference_params=inference_params,
                    return_dt_stats=True,
                    dt_token_slice=search_len,
                )
            else:
                hidden_states, residual = layer(hidden_states, residual, inference_params=inference_params)

        if not self.fused_add_norm:
            residual = hidden_states if residual is None else residual + self.drop_path(hidden_states)
            hidden_states = self.norm_f(residual.to(dtype=self.norm_f.weight.dtype))
        else:
            fused_fn = rms_norm_fn if isinstance(self.norm_f, RMSNorm) else layer_norm_fn
            hidden_states = fused_fn(
                self.drop_path(hidden_states),
                self.norm_f.weight,
                self.norm_f.bias,
                eps=self.norm_f.eps,
                residual=residual,
                prenorm=False,
                residual_in_fp32=self.residual_in_fp32,
            )

        if self.final_pool_type == "all":
            pooled = hidden_states
        elif self.final_pool_type == "mean":
            pooled = hidden_states.mean(dim=1)
        elif self.final_pool_type == "none":
            pooled = hidden_states[:, -1, :]
        else:
            raise NotImplementedError(f"Unsupported final_pool_type: {self.final_pool_type}")

        if return_dt_stats:
            assert dt_stats is not None
            return pooled, dt_stats
        return pooled

    def forward_features(self, z: Tensor, x: Tensor, inference_params=None) -> Tensor:
        """Encode concatenated template and search patch tokens (backward-compatible wrapper)."""
        z_tokens = self.encode_template(z)
        return self.forward_features_cached(z_tokens, x, inference_params=inference_params, return_dt_stats=False)


def build_vim_small(
    img_size: int = 256,
    template_size: int = 128,
    stride: int = 16,
    drop_path_rate: float = 0.1,
) -> VisionMamba:
    """Instantiate the Vim-Small backbone (embed_dim=384, depth=24)."""
    return VisionMamba(
        img_size=img_size,
        template_size=template_size,
        patch_size=16,
        stride=stride,
        depth=24,
        embed_dim=384,
        drop_path_rate=drop_path_rate,
        rms_norm=True,
        residual_in_fp32=True,
        fused_add_norm=True,
        final_pool_type="all",
        if_abs_pos_embed=True,
        bimamba_type="v2",
        if_cls_token=True,
        if_devide_out=True,
    )


def build_vim_tiny(
    img_size: int = 256,
    template_size: int = 128,
    stride: int = 16,
    drop_path_rate: float = 0.1,
) -> VisionMamba:
    """Instantiate the Vim-Tiny backbone (embed_dim=192, depth=24)."""
    return VisionMamba(
        img_size=img_size,
        template_size=template_size,
        patch_size=16,
        stride=stride,
        depth=24,
        embed_dim=192,
        drop_path_rate=drop_path_rate,
        rms_norm=True,
        residual_in_fp32=True,
        fused_add_norm=True,
        final_pool_type="all",
        if_abs_pos_embed=True,
        bimamba_type="v2",
        if_cls_token=True,
        if_devide_out=True,
    )


_BACKBONE_BUILDERS = {
    "vim_small": build_vim_small,
    "vim_small_patch16_224_bimambav2_final_pool_mean_abs_pos_embed_with_midclstok_div2": build_vim_small,
    "vim_tiny": build_vim_tiny,
    "vim_tiny_patch16_224_bimambav2_final_pool_mean_abs_pos_embed_with_midclstok_div2": build_vim_tiny,
}


def build_backbone(
    name: str,
    img_size: int = 256,
    template_size: int = 128,
    stride: int = 16,
    drop_path_rate: float = 0.1,
) -> VisionMamba:
    """Build a VisionMamba backbone by clean name or legacy identifier."""
    if name not in _BACKBONE_BUILDERS:
        supported = ", ".join(sorted(_BACKBONE_BUILDERS))
        raise ValueError(f"Unsupported backbone '{name}'. Supported: {supported}")
    return _BACKBONE_BUILDERS[name](
        img_size=img_size,
        template_size=template_size,
        stride=stride,
        drop_path_rate=drop_path_rate,
    )
