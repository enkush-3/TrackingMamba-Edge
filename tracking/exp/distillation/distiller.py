"""Small-to-Tiny (Vim-Small teacher -> Vim-Tiny student) distillation wrapper."""

import logging
from typing import Any, Union

import torch
import torch.nn as nn

from trackingmamba.config.loader import AppConfig, load_config
from trackingmamba.config.pipeline_configs import FinetuneS2TConfig
from trackingmamba.models.tracking_mamba import (
    TrackingMamba,
    build_tracking_mamba,
)
from trackingmamba.models.checkpoint import load_imagenet_backbone_weights

logger = logging.getLogger(__name__)


class SmallToTinyDistiller(nn.Module):
    """Wraps frozen Vim-Small teacher, trainable Vim-Tiny student, and training-only KD projector.

    The optional `feat_projector` lives outside `self.student`, guaranteeing `self.student.state_dict()`
    contains only clean inference weights compatible with `TrackingEngine` (`strict=True`).
    """

    def __init__(self, cfg: FinetuneS2TConfig, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        self.device = device
        self._backbone_frozen: bool = False

        # 1. Load frozen Vim-Small teacher (read-only checkpoint)
        self.teacher_app_cfg: AppConfig = load_config(
            model_config_path=cfg.teacher.config,
            checkpoint_override=str(cfg.teacher.checkpoint),
            device_override=str(device),
        )
        self.teacher: TrackingMamba = build_tracking_mamba(
            self.teacher_app_cfg,
            device=device,
            load_weights=True,
            eval_mode=True,
        )
        if cfg.teacher.freeze:
            for p in self.teacher.parameters():
                p.requires_grad = False
        self.teacher.eval()

        # 2. Build Vim-Tiny student and load read-only ImageNet pretrained backbone weights
        self.student_app_cfg: AppConfig = load_config(
            model_config_path=cfg.student.config,
            device_override=str(device),
        )
        self.student: TrackingMamba = build_tracking_mamba(
            self.student_app_cfg,
            device=device,
            load_weights=False,
            head_channels_override=cfg.student.head_channels,
            eval_mode=False,
        )
        self.student_init_info: dict[str, Any] = load_imagenet_backbone_weights(
            self.student,
            cfg.student.pretrained_backbone,
        )
        # Initialize CenterNet heatmap head bias to prior p=0.1 (-2.19) to avoid focal loss explosion
        if self.student.box_head.conv5_ctr.bias is not None:
            nn.init.constant_(self.student.box_head.conv5_ctr.bias, -2.19)
        # Keep unused legacy cls_token frozen to avoid wasted optimizer state
        if hasattr(self.student.backbone, "cls_token"):
            self.student.backbone.cls_token.requires_grad = False

        # 3. Optional training-only linear projector (192 -> 384) for intermediate search-token KD
        self.use_feat_kd = cfg.loss.kd_feat_weight > 0.0
        self.feat_projector: nn.Module | None
        if self.use_feat_kd:
            student_dim = int(self.student.backbone.embed_dim)
            teacher_dim = int(self.teacher.backbone.embed_dim)
            self.feat_projector = nn.Sequential(
                nn.LayerNorm(student_dim),
                nn.Linear(student_dim, teacher_dim),
            ).to(device)
        else:
            self.feat_projector = None

        self.teacher_params = sum(p.numel() for p in self.teacher.parameters())
        self.student_params = sum(p.numel() for p in self.student.parameters())
        self.projector_params = (
            sum(p.numel() for p in self.feat_projector.parameters()) if self.feat_projector is not None else 0
        )

    def train(self, mode: bool = True) -> "SmallToTinyDistiller":
        """Switch student/projector mode while ALWAYS keeping frozen teacher in eval()."""
        super().train(mode)
        self.teacher.eval()
        if mode and self._backbone_frozen:
            self.student.backbone.eval()
        return self

    def configure_stage(
        self,
        epoch: int,
        head_warmup_epochs: int,
        unfreeze_last_n_blocks: Union[str, int],
    ) -> str:
        """Apply 2-stage freezing: head warmup first, then unfreeze full or last-N student blocks."""
        # Always keep head + projector trainable
        for p in self.student.box_head.parameters():
            p.requires_grad = True
        if self.feat_projector is not None:
            for p in self.feat_projector.parameters():
                p.requires_grad = True

        if epoch <= head_warmup_epochs:
            for p in self.student.backbone.parameters():
                p.requires_grad = False
            self._backbone_frozen = True
            self.student.backbone.eval()
            stage_label = f"Stage-1 HeadWarmup (backbone frozen, ep {epoch}/{head_warmup_epochs})"
        else:
            if str(unfreeze_last_n_blocks).lower() == "all":
                for p in self.student.backbone.parameters():
                    p.requires_grad = True
                if hasattr(self.student.backbone, "cls_token"):
                    self.student.backbone.cls_token.requires_grad = False
                self._backbone_frozen = False
                stage_label = "Stage-2 FullUnfreeze (all 24 blocks trainable)"
            else:
                n_blocks = max(0, int(unfreeze_last_n_blocks))
                for p in self.student.backbone.parameters():
                    p.requires_grad = False
                if n_blocks > 0:
                    total_layers = len(self.student.backbone.layers)
                    for layer in self.student.backbone.layers[max(0, total_layers - n_blocks):]:
                        for p in layer.parameters():
                            p.requires_grad = True
                    for p in self.student.backbone.norm_f.parameters():
                        p.requires_grad = True
                    if hasattr(self.student.backbone, "pos_embed_x"):
                        self.student.backbone.pos_embed_x.requires_grad = True
                    if hasattr(self.student.backbone, "pos_embed_z"):
                        self.student.backbone.pos_embed_z.requires_grad = True
                    self._backbone_frozen = False
                    stage_label = f"Stage-2 PartialUnfreeze (last {n_blocks} blocks trainable)"
                else:
                    self._backbone_frozen = True
                    self.student.backbone.eval()
                    stage_label = "Stage-2 HeadOnly (0 backbone blocks unfrozen)"

        trainable_m = sum(p.numel() for p in self.trainable_parameters()) / 1e6
        logger.info("Epoch %d | %s | trainable=%.2fM params", epoch, stage_label, trainable_m)
        return stage_label

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return all currently trainable student + projector parameters (never teacher)."""
        params = [p for p in self.student.parameters() if p.requires_grad]
        if self.feat_projector is not None:
            params.extend(p for p in self.feat_projector.parameters() if p.requires_grad)
        return params

    def build_param_groups(
        self,
        head_lr: float,
        backbone_lr: float,
        weight_decay: float,
    ) -> list[dict[str, Any]]:
        """Build differential LR param groups respecting Mamba `_no_weight_decay` markers."""
        bb_decay: list[nn.Parameter] = []
        bb_no_decay: list[nn.Parameter] = []
        head_decay: list[nn.Parameter] = []
        head_no_decay: list[nn.Parameter] = []

        def _is_no_decay(name: str, param: nn.Parameter) -> bool:
            return (
                param.ndim <= 1
                or name.endswith(".bias")
                or getattr(param, "_no_weight_decay", False)
            )

        for name, param in self.student.backbone.named_parameters():
            if not param.requires_grad:
                continue
            if _is_no_decay(name, param):
                bb_no_decay.append(param)
            else:
                bb_decay.append(param)

        for name, param in self.student.box_head.named_parameters():
            if not param.requires_grad:
                continue
            if _is_no_decay(name, param):
                head_no_decay.append(param)
            else:
                head_decay.append(param)

        if self.feat_projector is not None:
            for name, param in self.feat_projector.named_parameters():
                if not param.requires_grad:
                    continue
                if _is_no_decay(name, param):
                    head_no_decay.append(param)
                else:
                    head_decay.append(param)

        groups: list[dict[str, Any]] = []
        if bb_decay:
            groups.append({"params": bb_decay, "lr": backbone_lr, "weight_decay": weight_decay, "group": "backbone"})
        if bb_no_decay:
            groups.append({"params": bb_no_decay, "lr": backbone_lr, "weight_decay": 0.0, "group": "backbone"})
        if head_decay:
            groups.append({"params": head_decay, "lr": head_lr, "weight_decay": weight_decay, "group": "head"})
        if head_no_decay:
            groups.append({"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0, "group": "head"})
        return groups

    def forward(
        self,
        template: torch.Tensor,
        search: torch.Tensor,
        gt_score_map: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Run frozen teacher + trainable student and return aligned outputs for KD and supervision."""
        with torch.no_grad():
            t_z = self.teacher.encode_template(template)
            teacher_out = self.teacher.forward_track(
                z_tokens=t_z,
                search=search,
                return_dt_stats=False,
                return_features=self.use_feat_kd,
            )
            teacher_out["pred_boxes_peak"] = self.teacher.box_head.cal_bbox(
                teacher_out["score_map"],
                teacher_out["size_map"],
                teacher_out["offset_map"],
            )

        s_z = self.student.encode_template(template)
        student_out = self.student.forward_track(
            z_tokens=s_z,
            search=search,
            return_dt_stats=False,
            return_features=self.use_feat_kd,
        )
        # Decode box at GT center for stable supervised L1/GIoU gradients
        student_out["pred_boxes_gt"] = self.student.box_head.cal_bbox(
            gt_score_map,
            student_out["size_map"],
            student_out["offset_map"],
        )
        # Decode box at teacher's peak center for box distillation
        student_out["pred_boxes_teacher_peak"] = self.student.box_head.cal_bbox(
            teacher_out["score_map"].detach(),
            student_out["size_map"],
            student_out["offset_map"],
        )
        # Decode box at student's own peak center for true inference-time metrics
        student_out["pred_boxes_peak"] = self.student.box_head.cal_bbox(
            student_out["score_map"],
            student_out["size_map"],
            student_out["offset_map"],
        )

        if self.use_feat_kd and self.feat_projector is not None:
            student_out["projected_search_feat"] = self.feat_projector(student_out["search_feat"])

        return student_out, teacher_out

    def clean_student_state_dict(self) -> dict[str, torch.Tensor]:
        """Return CPU student state_dict strictly excluding teacher and training-only KD projector."""
        return {k: v.detach().cpu() for k, v in self.student.state_dict().items()}
