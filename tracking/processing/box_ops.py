"""Bounding box format conversions and clipping utilities."""

from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    import torch


def box_cxcywh_to_xyxy(box: torch.Tensor) -> torch.Tensor:
    """Convert boxes from (cx, cy, w, h) to (x1, y1, x2, y2)."""
    x_c, y_c, w, h = box.unbind(-1)
    import torch
    return torch.stack((x_c - 0.5 * w, y_c - 0.5 * h, x_c + 0.5 * w, y_c + 0.5 * h), dim=-1)


def box_xywh_to_xyxy(box: torch.Tensor) -> torch.Tensor:
    """Convert boxes from (x1, y1, w, h) to (x1, y1, x2, y2)."""
    x1, y1, w, h = box.unbind(-1)
    import torch
    return torch.stack((x1, y1, x1 + w, y1 + h), dim=-1)


def box_xyxy_to_xywh(box: torch.Tensor) -> torch.Tensor:
    """Convert boxes from (x1, y1, x2, y2) to (x1, y1, w, h)."""
    x1, y1, x2, y2 = box.unbind(-1)
    import torch
    return torch.stack((x1, y1, x2 - x1, y2 - y1), dim=-1)


def box_xyxy_to_cxcywh(box: torch.Tensor) -> torch.Tensor:
    """Convert boxes from (x1, y1, x2, y2) to (cx, cy, w, h)."""
    x0, y0, x1, y1 = box.unbind(-1)
    import torch
    return torch.stack(((x0 + x1) / 2.0, (y0 + y1) / 2.0, x1 - x0, y1 - y0), dim=-1)


def clip_box(box: Sequence[float], height: int, width: int, margin: int = 0) -> list[float]:
    """Clip an [x, y, w, h] box to image boundaries with a minimum size margin."""
    x1, y1, w, h = box
    x2, y2 = x1 + w, y1 + h
    x1 = min(max(0, x1), width - margin)
    x2 = min(max(margin, x2), width)
    y1 = min(max(0, y1), height - margin)
    y2 = min(max(margin, y2), height)
    w = max(margin, x2 - x1)
    h = max(margin, y2 - y1)
    return [float(x1), float(y1), float(w), float(h)]
