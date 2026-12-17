"""Target crop extraction and tensor preprocessing."""

import math
from typing import Sequence

import cv2
import numpy as np
import torch


def to_rgb(frame: np.ndarray, color_format: str = "bgr") -> np.ndarray:
    """Convert a frame to RGB exactly once according to its declared input color format."""
    fmt = color_format.strip().lower()
    if fmt == "bgr":
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if fmt == "rgb":
        return frame
    raise ValueError(f"Unsupported input_color_format '{color_format}'. Expected 'bgr' or 'rgb'.")


def sample_target(
    image: np.ndarray,
    target_bbox: Sequence[float],
    search_area_factor: float,
    output_size: int,
) -> tuple[np.ndarray, float]:
    """Extract a square crop centered on target_bbox and resize to (output_size, output_size)."""
    x, y, w, h = (float(v) for v in target_bbox)
    crop_sz = math.ceil(math.sqrt(w * h) * search_area_factor)
    if crop_sz < 1:
        raise ValueError(f"Bounding box too small for crop extraction: {target_bbox}")

    x1 = round(x + 0.5 * w - crop_sz * 0.5)
    x2 = x1 + crop_sz
    y1 = round(y + 0.5 * h - crop_sz * 0.5)
    y2 = y1 + crop_sz

    img_h, img_w = image.shape[:2]
    x1_pad = max(0, -x1)
    x2_pad = max(x2 - img_w + 1, 0)
    y1_pad = max(0, -y1)
    y2_pad = max(y2 - img_h + 1, 0)

    im_crop = image[y1 + y1_pad : y2 - y2_pad, x1 + x1_pad : x2 - x2_pad, :]
    im_crop_padded = cv2.copyMakeBorder(
        im_crop, y1_pad, y2_pad, x1_pad, x2_pad, cv2.BORDER_CONSTANT
    )

    resize_factor = output_size / crop_sz
    im_crop_resized = cv2.resize(im_crop_padded, (output_size, output_size))
    return im_crop_resized, resize_factor


class ImagePreprocessor:
    """Normalize HWC uint8 image patches into (1, 3, H, W) float32 tensors."""

    def __init__(
        self,
        mean: Sequence[float],
        std: Sequence[float],
        device: torch.device,
    ) -> None:
        self.device = device
        self.mean = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)

    def process(self, img_arr: np.ndarray) -> torch.Tensor:
        """Convert an HWC uint8 image patch to normalized (1, 3, H, W) tensor on target device."""
        img_tensor = torch.tensor(img_arr, device=self.device).float().permute((2, 0, 1)).unsqueeze(dim=0)
        return ((img_tensor / 255.0) - self.mean) / self.std
