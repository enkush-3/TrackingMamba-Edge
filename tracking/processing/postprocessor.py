"""Hanning window penalty and bounding box decoding postprocessor."""

from dataclasses import dataclass
import math
from typing import Sequence

import torch

from trackingmamba.models.box_head import CenterPredictor
from trackingmamba.processing.box_ops import clip_box


def hann1d(size: int, centered: bool = True) -> torch.Tensor:
    """Generate a 1D cosine (Hanning) window."""
    if centered:
        return 0.5 * (1.0 - torch.cos((2.0 * math.pi / (size + 1)) * torch.arange(1, size + 1).float()))
    half = 0.5 * (1.0 + torch.cos((2.0 * math.pi / (size + 2)) * torch.arange(0, size // 2 + 1).float()))
    return torch.cat([half, half[1 : size - size // 2].flip((0,))])


def hann2d(size: int | Sequence[int], centered: bool = True) -> torch.Tensor:
    """Generate a 2D cosine window of shape (1, 1, H, W)."""
    h, w = (size, size) if isinstance(size, int) else (int(size[0]), int(size[1]))
    return hann1d(h, centered).reshape(1, 1, -1, 1) * hann1d(w, centered).reshape(1, 1, 1, -1)


def map_box_back(
    prev_state: Sequence[float],
    pred_box: Sequence[float],
    search_size: int,
    resize_factor: float,
) -> list[float]:
    """Map predicted (cx, cy, w, h) in search-crop coordinates back to image [x, y, w, h]."""
    cx_prev = prev_state[0] + 0.5 * prev_state[2]
    cy_prev = prev_state[1] + 0.5 * prev_state[3]
    cx, cy, w, h = pred_box
    half_side = 0.5 * search_size / resize_factor
    cx_real = cx + (cx_prev - half_side)
    cy_real = cy + (cy_prev - half_side)
    return [cx_real - 0.5 * w, cy_real - 0.5 * h, w, h]


@dataclass
class DecodedOutput:
    """Decoded prediction in image coordinates with confidence scores."""

    bbox: list[float]
    score: float
    response_score: float
    response: torch.Tensor


class CenterPostprocessor:
    """Applies Hanning spatial penalty and decodes CenterPredictor maps."""

    def __init__(
        self,
        feat_sz: int,
        search_size: int,
        clip_margin: int,
        device: torch.device,
    ) -> None:
        self.search_size = search_size
        self.clip_margin = clip_margin
        self.output_window = hann2d(feat_sz, centered=True).to(device)

    def decode(
        self,
        score_map: torch.Tensor,
        size_map: torch.Tensor,
        offset_map: torch.Tensor,
        box_head: CenterPredictor,
        prev_state: Sequence[float],
        resize_factor: float,
        image_height: int,
        image_width: int,
    ) -> DecodedOutput:
        """Apply Hanning window, decode bbox, map to image frame, and clip."""
        score_f32 = score_map.float()
        size_f32 = size_map.float()
        offset_f32 = offset_map.float()
        response = self.output_window * score_f32
        pred_boxes, max_resp = box_head.cal_bbox(response, size_f32, offset_f32, return_score=True)
        pred_box = (pred_boxes.view(-1, 4).mean(dim=0) * self.search_size / resize_factor).tolist()

        mapped = map_box_back(prev_state, pred_box, self.search_size, resize_factor)
        clipped = clip_box(mapped, image_height, image_width, margin=self.clip_margin)

        raw_score = float(score_f32.max().item())
        response_score = float(max_resp.item())
        return DecodedOutput(
            bbox=clipped,
            score=raw_score,
            response_score=response_score,
            response=response,
        )
