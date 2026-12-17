"""TrackingMamba top-level model assembly, strict checkpoint loader, and ImageNet Vim backbone loader."""

import logging
from typing import Optional

import torch
import torch.nn as nn

from trackingmamba.config.loader import AppConfig
from trackingmamba.models.box_head import CenterPredictor, build_box_head
from trackingmamba.models.vim_backbone import VisionMamba, build_backbone
from trackingmamba.models.checkpoint import load_checkpoint

logger = logging.getLogger(__name__)


class TrackingMamba(nn.Module):
    """Single-stream Vision Mamba tracker with a CenterPredictor head."""

    def __init__(self, backbone: VisionMamba, box_head: CenterPredictor) -> None:
        super().__init__()
        self.backbone = backbone
        self.box_head = box_head
        self.feat_sz_s = int(box_head.feat_sz)
        self.feat_len_s = int(box_head.feat_sz ** 2)

    def encode_template(self, template: torch.Tensor) -> torch.Tensor:
        """Compute cached template patch + positional tokens once at initialization."""
        return self.backbone.encode_template(template)

    def forward_track(
        self,
        z_tokens: torch.Tensor,
        search: torch.Tensor,
        return_dt_stats: bool = False,
        return_features: bool = False,
    ) -> dict[str, torch.Tensor]:
        """CUDA-Graph-friendly tracking pass using cached z_tokens and no redundant cal_bbox."""
        if return_dt_stats:
            tokens, dt_stats = self.backbone.forward_features_cached(
                z_tokens=z_tokens,
                x=search,
                return_dt_stats=True,
            )
        else:
            tokens = self.backbone.forward_features_cached(
                z_tokens=z_tokens,
                x=search,
                return_dt_stats=False,
            )
            dt_stats = None

        search_feature = tokens[:, -self.feat_len_s:]
        opt = search_feature.unsqueeze(-1).permute((0, 3, 2, 1)).contiguous()
        channels = opt.size(2)
        opt_feat = opt.view(-1, channels, self.feat_sz_s, self.feat_sz_s)

        # Call get_score_map directly so box_head.cal_bbox runs only once (in postprocessor).
        score_map_ctr, size_map, offset_map = self.box_head.get_score_map(opt_feat)
        out: dict[str, torch.Tensor] = {
            "score_map": score_map_ctr,
            "size_map": size_map,
            "offset_map": offset_map,
        }
        if dt_stats is not None:
            out["dt_stats"] = dt_stats
        if return_features:
            out["search_feat"] = search_feature
            out["template_feat"] = tokens[:, :-self.feat_len_s]
        return out

    def forward(
        self,
        template: torch.Tensor,
        search: torch.Tensor,
        gt_score_map: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Full forward computing template tokens, score maps, pred_boxes, and optional KD features."""
        z_tokens = self.encode_template(template)
        out = self.forward_track(
            z_tokens=z_tokens,
            search=search,
            return_dt_stats=False,
            return_features=return_features,
        )
        score_for_box = out["score_map"] if gt_score_map is None else gt_score_map
        bbox = self.box_head.cal_bbox(score_for_box, out["size_map"], out["offset_map"])
        out["pred_boxes"] = bbox.view(template.size(0), 1, 4)
        return out


def build_tracking_mamba(
    config: AppConfig,
    device: torch.device,
    load_weights: bool = True,
    head_channels_override: Optional[int] = None,
    eval_mode: bool = True,
) -> TrackingMamba:
    """Construct TrackingMamba from AppConfig, optionally load checkpoint, and move to device."""
    backbone = build_backbone(
        name=config.model.backbone,
        img_size=config.tracker.search_size,
        template_size=config.tracker.template_size,
        stride=config.model.stride,
        drop_path_rate=config.model.drop_path_rate,
    )
    box_head = build_box_head(
        head_type=config.model.head_type,
        hidden_dim=backbone.embed_dim,
        head_channels=head_channels_override if head_channels_override is not None else config.model.head_channels,
        search_size=config.tracker.search_size,
        stride=config.model.stride,
    )
    model = TrackingMamba(backbone=backbone, box_head=box_head)

    ckpt_label = "unloaded"
    if load_weights:
        load_checkpoint(model, config.model.checkpoint)
        ckpt_label = config.model.checkpoint.name

    model.to(device)
    if eval_mode:
        model.eval()

    num_params_m = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(
        "Loaded %s (%.2fM params) | ckpt=%s | device=%s",
        config.model.name,
        num_params_m,
        ckpt_label,
        device,
    )
    return model
