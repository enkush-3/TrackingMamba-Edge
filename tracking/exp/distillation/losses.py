"""Supervised tracking losses and Small-to-Tiny knowledge-distillation losses."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from trackingmamba.config.pipeline_configs import FinetuneLossConfig
from trackingmamba.processing.box_ops import box_cxcywh_to_xyxy


def generalized_box_iou(
    boxes1_xyxy: torch.Tensor,
    boxes2_xyxy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute elementwise (IoU, GIoU) for aligned [B, 4] xyxy boxes in float32."""
    b1 = boxes1_xyxy.float()
    b2 = boxes2_xyxy.float()

    x1_1, y1_1, x2_1, y2_1 = b1.unbind(-1)
    x1_2, y1_2, x2_2, y2_2 = b2.unbind(-1)

    area1 = (x2_1 - x1_1).clamp(min=0.0) * (y2_1 - y1_1).clamp(min=0.0)
    area2 = (x2_2 - x1_2).clamp(min=0.0) * (y2_2 - y1_2).clamp(min=0.0)

    inter_x1 = torch.maximum(x1_1, x1_2)
    inter_y1 = torch.maximum(y1_1, y1_2)
    inter_x2 = torch.minimum(x2_1, x2_2)
    inter_y2 = torch.minimum(y2_1, y2_2)
    inter = (inter_x2 - inter_x1).clamp(min=0.0) * (inter_y2 - inter_y1).clamp(min=0.0)

    union = (area1 + area2 - inter).clamp(min=1e-6)
    iou = inter / union

    enc_x1 = torch.minimum(x1_1, x1_2)
    enc_y1 = torch.minimum(y1_1, y1_2)
    enc_x2 = torch.maximum(x2_1, x2_2)
    enc_y2 = torch.maximum(y2_1, y2_2)
    enc_area = ((enc_x2 - enc_x1).clamp(min=0.0) * (enc_y2 - enc_y1).clamp(min=0.0)).clamp(min=1e-6)

    giou = iou - (enc_area - union) / enc_area
    return iou, giou


def center_focal_loss(
    pred_score_map: torch.Tensor,
    gt_score_map: torch.Tensor,
    alpha: float = 2.0,
    beta: float = 4.0,
) -> torch.Tensor:
    """Penalty-reduced CornerNet / CenterNet focal loss on clamped probability heatmaps."""
    pred = pred_score_map.float().clamp(min=1e-4, max=1.0 - 1e-4)
    gt = gt_score_map.float()

    pos_inds = gt.eq(1.0).float()
    neg_inds = gt.lt(1.0).float()
    neg_weights = torch.pow(1.0 - gt, beta)

    pos_loss = -torch.log(pred) * torch.pow(1.0 - pred, alpha) * pos_inds
    neg_loss = -torch.log(1.0 - pred) * torch.pow(pred, alpha) * neg_weights * neg_inds

    num_pos = pos_inds.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


def kd_score_map_loss(
    student_score: torch.Tensor,
    teacher_score: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """Temperature-scaled spatial KL divergence + confidence-calibrating MSE on score maps."""
    s_prob = student_score.float().clamp(min=1e-4, max=1.0 - 1e-4)
    t_prob = teacher_score.detach().float().clamp(min=1e-4, max=1.0 - 1e-4)

    s_logit = torch.logit(s_prob).flatten(1)
    t_logit = torch.logit(t_prob).flatten(1)

    temp = max(0.1, float(temperature))
    kl_loss = F.kl_div(
        F.log_softmax(s_logit / temp, dim=-1),
        F.softmax(t_logit / temp, dim=-1),
        reduction="batchmean",
    ) * (temp * temp)
    calib_mse = F.mse_loss(s_prob, t_prob) * 10.0
    return kl_loss + calib_mse


def kd_box_loss(
    student_boxes_cxcywh: torch.Tensor,
    teacher_boxes_cxcywh: torch.Tensor,
) -> torch.Tensor:
    """L1 + GIoU distillation loss aligning student boxes to frozen teacher boxes."""
    s_box = student_boxes_cxcywh.float()
    t_box = teacher_boxes_cxcywh.detach().float()
    l1 = F.l1_loss(s_box, t_box)
    _, giou = generalized_box_iou(box_cxcywh_to_xyxy(s_box), box_cxcywh_to_xyxy(t_box))
    return l1 + (1.0 - giou).mean()


def kd_feature_loss(
    projected_student_feat: torch.Tensor,
    teacher_feat: torch.Tensor,
) -> torch.Tensor:
    """Scale-invariant cosine + normalized MSE feature distillation on search tokens."""
    s_f = projected_student_feat.float()
    t_f = teacher_feat.detach().float()
    cos_loss = (1.0 - F.cosine_similarity(s_f, t_f, dim=-1)).mean()
    mse_loss = F.mse_loss(F.normalize(s_f, dim=-1), F.normalize(t_f, dim=-1))
    return cos_loss + mse_loss


class S2TDistillationLoss(nn.Module):
    """Combined supervised tracking loss + Small-to-Tiny knowledge-distillation loss."""

    def __init__(self, cfg: FinetuneLossConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        student_out: dict[str, torch.Tensor],
        teacher_out: dict[str, torch.Tensor],
        gt_bbox: torch.Tensor,
        gt_score_map: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total weighted loss and detached scalar breakdown."""
        gt_box = gt_bbox.float()
        s_box_gt = student_out["pred_boxes_gt"].float()

        loss_focal = center_focal_loss(student_out["score_map"], gt_score_map)
        loss_l1 = F.l1_loss(s_box_gt, gt_box)
        sup_iou, sup_giou = generalized_box_iou(box_cxcywh_to_xyxy(s_box_gt), box_cxcywh_to_xyxy(gt_box))
        loss_giou = (1.0 - sup_giou).mean()

        total = (
            self.cfg.focal_weight * loss_focal
            + self.cfg.l1_weight * loss_l1
            + self.cfg.giou_weight * loss_giou
        )

        loss_kd_score_val = 0.0
        if self.cfg.kd_score_weight > 0.0:
            loss_kd_score = kd_score_map_loss(
                student_out["score_map"],
                teacher_out["score_map"],
                temperature=self.cfg.kd_temperature,
            )
            total = total + self.cfg.kd_score_weight * loss_kd_score
            loss_kd_score_val = float(loss_kd_score.detach().item())

        loss_kd_box_val = 0.0
        if self.cfg.kd_box_weight > 0.0:
            loss_kd_box = kd_box_loss(
                student_out["pred_boxes_teacher_peak"],
                teacher_out["pred_boxes_peak"],
            )
            total = total + self.cfg.kd_box_weight * loss_kd_box
            loss_kd_box_val = float(loss_kd_box.detach().item())

        loss_kd_feat_val = 0.0
        if self.cfg.kd_feat_weight > 0.0 and "projected_search_feat" in student_out and "search_feat" in teacher_out:
            loss_kd_feat = kd_feature_loss(
                student_out["projected_search_feat"],
                teacher_out["search_feat"],
            )
            total = total + self.cfg.kd_feat_weight * loss_kd_feat
            loss_kd_feat_val = float(loss_kd_feat.detach().item())

        metrics = {
            "total": float(total.detach().item()),
            "focal": float(loss_focal.detach().item()),
            "l1": float(loss_l1.detach().item()),
            "giou": float(loss_giou.detach().item()),
            "kd_score": loss_kd_score_val,
            "kd_box": loss_kd_box_val,
            "kd_feat": loss_kd_feat_val,
            "sup_iou": float(sup_iou.detach().mean().item()),
        }
        return total, metrics
