"""Occlusion-aware PyTorch pair dataset matching exact inference preprocessing math."""

import json
import math
from pathlib import Path
import random
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from trackingmamba.processing.preprocessor import sample_target

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def _gaussian_radius(det_size: tuple[float, float], min_overlap: float = 0.7) -> float:
    """CornerNet / CenterNet Gaussian radius helper."""
    height, width = det_size
    a1 = 1.0
    b1 = height + width
    c1 = width * height * (1.0 - min_overlap) / (1.0 + min_overlap)
    sq1 = math.sqrt(max(0.0, b1 ** 2 - 4.0 * a1 * c1))
    r1 = (b1 + sq1) / 2.0

    a2 = 4.0
    b2 = 2.0 * (height + width)
    c2 = (1.0 - min_overlap) * width * height
    sq2 = math.sqrt(max(0.0, b2 ** 2 - 4.0 * a2 * c2))
    r2 = (b2 + sq2) / 2.0

    a3 = 4.0 * min_overlap
    b3 = -2.0 * min_overlap * (height + width)
    c3 = (min_overlap - 1.0) * width * height
    sq3 = math.sqrt(max(0.0, b3 ** 2 - 4.0 * a3 * c3))
    r3 = (b3 + sq3) / (2.0 * a3) if a3 > 0 else 1.0

    return max(0.0, min(r1, r2, r3))


def generate_gaussian_heatmap(
    cx_norm: float,
    cy_norm: float,
    w_norm: float,
    h_norm: float,
    feat_sz: int = 16,
) -> np.ndarray:
    """Generate a (1, feat_sz, feat_sz) CenterNet Gaussian target heatmap with exact peak 1.0."""
    heatmap = np.zeros((feat_sz, feat_sz), dtype=np.float32)
    ix = int(np.clip(math.floor(cx_norm * feat_sz), 0, feat_sz - 1))
    iy = int(np.clip(math.floor(cy_norm * feat_sz), 0, feat_sz - 1))

    radius = max(1, int(round(_gaussian_radius((h_norm * feat_sz, w_norm * feat_sz), min_overlap=0.7))))
    sigma = max(0.8, (2.0 * radius + 1.0) / 6.0)

    yy, xx = np.ogrid[:feat_sz, :feat_sz]
    dist_sq = (xx - ix) ** 2 + (yy - iy) ** 2
    heatmap = np.exp(-dist_sq / (2.0 * sigma * sigma)).astype(np.float32)
    heatmap[heatmap < 1e-4] = 0.0
    heatmap[iy, ix] = 1.0
    return heatmap[None, :, :]


def _apply_color_jitter(img_rgb: np.ndarray, strength: float, rng: random.Random) -> np.ndarray:
    """Lightweight brightness/contrast/channel jitter on uint8 RGB crop."""
    if strength <= 0.0:
        return img_rgb
    arr = img_rgb.astype(np.float32)
    # Brightness & contrast
    alpha = 1.0 + rng.uniform(-strength, strength)
    beta = rng.uniform(-strength, strength) * 32.0
    arr = arr * alpha + beta
    # Subtle per-channel gain
    gains = np.array(
        [1.0 + rng.uniform(-0.5 * strength, 0.5 * strength) for _ in range(3)],
        dtype=np.float32,
    ).reshape(1, 1, 3)
    arr = arr * gains
    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


def _normalize_crop(crop_rgb: np.ndarray) -> torch.Tensor:
    """Convert HWC uint8 RGB crop to normalized CHW float32 tensor (matching ImagePreprocessor)."""
    arr = crop_rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(arr))


def _jitter_bbox(
    bbox: Sequence[float],
    center_jitter: float,
    scale_jitter: float,
    rng: random.Random,
) -> list[float]:
    """Perturb [x, y, w, h] center and scale around the true target box."""
    x, y, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    cx = x + 0.5 * w
    cy = y + 0.5 * h
    scale = math.exp(rng.uniform(-scale_jitter, scale_jitter)) if scale_jitter > 0.0 else 1.0
    jw = max(4.0, w * scale)
    jh = max(4.0, h * scale)
    sz = math.sqrt(jw * jh)
    jcx = cx + rng.uniform(-center_jitter, center_jitter) * sz if center_jitter > 0.0 else cx
    jcy = cy + rng.uniform(-center_jitter, center_jitter) * sz if center_jitter > 0.0 else cy
    return [jcx - 0.5 * jw, jcy - 0.5 * jh, jw, jh]


def _extract_pair_crop_and_label(
    image_rgb: np.ndarray,
    crop_bbox: Sequence[float],
    gt_bbox: Sequence[float],
    area_factor: float,
    output_size: int,
) -> tuple[np.ndarray, list[float]]:
    """Extract square crop via `sample_target` and map `gt_bbox` into normalized [cx, cy, w, h]."""
    crop, _ = sample_target(image_rgb, crop_bbox, area_factor, output_size)
    cx_j = float(crop_bbox[0]) + 0.5 * float(crop_bbox[2])
    cy_j = float(crop_bbox[1]) + 0.5 * float(crop_bbox[3])
    crop_sz = float(math.ceil(math.sqrt(float(crop_bbox[2]) * float(crop_bbox[3])) * area_factor))
    x1 = round(cx_j - 0.5 * crop_sz)
    y1 = round(cy_j - 0.5 * crop_sz)

    gx, gy, gw, gh = (float(v) for v in gt_bbox)
    gt_cx_norm = (gx + 0.5 * gw - x1) / crop_sz
    gt_cy_norm = (gy + 0.5 * gh - y1) / crop_sz
    gt_w_norm = gw / crop_sz
    gt_h_norm = gh / crop_sz
    return crop, [gt_cx_norm, gt_cy_norm, gt_w_norm, gt_h_norm]


class PersonPairDataset(Dataset):
    """Occlusion-aware template/search pair dataset backed by a prepared person manifest."""

    def __init__(
        self,
        manifest_path: Path,
        data_dir: Path,
        samples_per_epoch: int,
        template_size: int = 128,
        search_size: int = 256,
        template_factor: float = 2.0,
        search_factor: float = 4.0,
        feat_sz: int = 16,
        max_frame_gap: int = 60,
        occlusion_sample_weight: float = 2.0,
        template_jitter: float = 0.05,
        search_jitter: float = 0.35,
        search_scale_jitter: float = 0.25,
        color_jitter: float = 0.20,
        horizontal_flip: float = 0.5,
        is_train: bool = True,
        seed: int = 42,
    ) -> None:
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Prepared manifest not found: {manifest_path}. Run `python -m trackingmamba.data.prepare` first."
            )

        with manifest_path.open("r", encoding="utf-8") as fh:
            manifest = json.load(fh)

        self.tracks: list[dict[str, Any]] = manifest.get("tracks", [])
        if not self.tracks:
            raise RuntimeError(f"Manifest {manifest_path} contains zero tracks.")

        self.data_dir = data_dir
        self.samples_per_epoch = int(samples_per_epoch)
        self.template_size = int(template_size)
        self.search_size = int(search_size)
        self.template_factor = float(template_factor)
        self.search_factor = float(search_factor)
        self.feat_sz = int(feat_sz)
        self.max_frame_gap = max(1, int(max_frame_gap))
        self.template_jitter = float(template_jitter) if is_train else 0.0
        self.search_jitter = float(search_jitter) if is_train else 0.15
        self.search_scale_jitter = float(search_scale_jitter) if is_train else 0.10
        self.color_jitter = float(color_jitter) if is_train else 0.0
        self.horizontal_flip = float(horizontal_flip) if is_train else 0.0
        self.is_train = bool(is_train)
        self.seed = int(seed)
        self.clean_vis_thresh = 0.70

        # Build track sampling weights (length-aware + occlusion boost)
        weights: list[float] = []
        self._occ_indices_per_track: list[list[int]] = []
        self._clean_indices_per_track: list[list[int]] = []
        for t in self.tracks:
            vis_list = t["visibility"]
            occ_idx = [i for i, v in enumerate(vis_list) if float(v) < self.clean_vis_thresh]
            clean_idx = [i for i, v in enumerate(vis_list) if float(v) >= self.clean_vis_thresh]
            self._occ_indices_per_track.append(occ_idx)
            self._clean_indices_per_track.append(clean_idx)

            base_w = math.sqrt(float(len(t["frames"])))
            if is_train and occ_idx:
                base_w *= max(1.0, float(occlusion_sample_weight))
            weights.append(base_w)

        total_w = sum(weights)
        self._cum_weights: list[float] = []
        acc = 0.0
        for w in weights:
            acc += w / total_w
            self._cum_weights.append(acc)
        self._cum_weights[-1] = 1.0

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _pick_track_index(self, rng: random.Random) -> int:
        u = rng.random()
        lo, hi = 0, len(self._cum_weights) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self._cum_weights[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def _load_frame_rgb(self, track: dict[str, Any], frame_id: int) -> np.ndarray:
        frame_path = self.data_dir / track["img_dir"] / track["img_fmt"].format(int(frame_id))
        img_bgr = cv2.imread(str(frame_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Unable to load frame image: {frame_path}")
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    def _sample_pair_indices(self, track_idx: int, rng: random.Random) -> tuple[int, int]:
        track = self.tracks[track_idx]
        n = len(track["frames"])
        clean_idx = self._clean_indices_per_track[track_idx]
        occ_idx = self._occ_indices_per_track[track_idx]

        # Prefer clean template frame (realistic initialization), and allow occluded search frames
        t_idx = rng.choice(clean_idx) if clean_idx else rng.randrange(n)
        t_frame = track["frames"][t_idx]

        # Find search candidates within max_frame_gap
        nearby = [
            i
            for i, f_id in enumerate(track["frames"])
            if 0 < abs(f_id - t_frame) <= self.max_frame_gap
        ]
        if not nearby:
            nearby = [i for i in range(n) if i != t_idx] or [t_idx]

        if self.is_train and occ_idx:
            nearby_occ = [i for i in nearby if float(track["visibility"][i]) < self.clean_vis_thresh]
            if nearby_occ and rng.random() < 0.5:
                return t_idx, rng.choice(nearby_occ)

        return t_idx, rng.choice(nearby)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        # Deterministic per-index RNG for validation; varied RNG for training
        rng = random.Random(self.seed + index * 9973) if not self.is_train else random.Random()

        for _ in range(10):
            track_idx = self._pick_track_index(rng)
            track = self.tracks[track_idx]
            t_idx, s_idx = self._sample_pair_indices(track_idx, rng)

            t_bbox = track["boxes"][t_idx]
            s_bbox = track["boxes"][s_idx]
            s_vis = float(track["visibility"][s_idx])

            t_crop_bbox = _jitter_bbox(t_bbox, self.template_jitter, 0.5 * self.template_jitter, rng)

            # Retry jitter up to 6 times to guarantee GT target center stays strictly inside search crop
            s_crop_bbox = s_bbox
            gt_norm = [0.5, 0.5, 0.25, 0.25]
            valid_jitter = False
            for _j in range(6):
                cand = _jitter_bbox(s_bbox, self.search_jitter, self.search_scale_jitter, rng)
                crop_sz = float(math.ceil(math.sqrt(cand[2] * cand[3]) * self.search_factor))
                if crop_sz < 4.0:
                    continue
                x1 = round(cand[0] + 0.5 * cand[2] - 0.5 * crop_sz)
                y1 = round(cand[1] + 0.5 * cand[3] - 0.5 * crop_sz)
                cx_n = (s_bbox[0] + 0.5 * s_bbox[2] - x1) / crop_sz
                cy_n = (s_bbox[1] + 0.5 * s_bbox[3] - y1) / crop_sz
                w_n = s_bbox[2] / crop_sz
                h_n = s_bbox[3] / crop_sz
                if 0.08 <= cx_n <= 0.92 and 0.08 <= cy_n <= 0.92 and 0.02 <= w_n <= 0.98 and 0.02 <= h_n <= 0.98:
                    s_crop_bbox = cand
                    gt_norm = [cx_n, cy_n, w_n, h_n]
                    valid_jitter = True
                    break

            if not valid_jitter:
                s_crop_bbox = s_bbox

            try:
                t_img = self._load_frame_rgb(track, track["frames"][t_idx])
                s_img = (
                    t_img
                    if track["frames"][s_idx] == track["frames"][t_idx]
                    else self._load_frame_rgb(track, track["frames"][s_idx])
                )
            except FileNotFoundError:
                continue

            t_crop, _ = sample_target(t_img, t_crop_bbox, self.template_factor, self.template_size)
            s_crop, gt_norm = _extract_pair_crop_and_label(
                s_img, s_crop_bbox, s_bbox, self.search_factor, self.search_size
            )
            gt_norm = [
                float(np.clip(gt_norm[0], 0.02, 0.98)),
                float(np.clip(gt_norm[1], 0.02, 0.98)),
                float(np.clip(gt_norm[2], 0.01, 0.99)),
                float(np.clip(gt_norm[3], 0.01, 0.99)),
            ]

            if self.horizontal_flip > 0.0 and rng.random() < self.horizontal_flip:
                t_crop = cv2.flip(t_crop, 1)
                s_crop = cv2.flip(s_crop, 1)
                gt_norm[0] = 1.0 - gt_norm[0]

            if self.color_jitter > 0.0:
                t_crop = _apply_color_jitter(t_crop, self.color_jitter, rng)
                s_crop = _apply_color_jitter(s_crop, self.color_jitter, rng)

            heatmap = generate_gaussian_heatmap(
                gt_norm[0], gt_norm[1], gt_norm[2], gt_norm[3], feat_sz=self.feat_sz
            )
            return {
                "template": _normalize_crop(t_crop),
                "search": _normalize_crop(s_crop),
                "gt_bbox": torch.tensor(gt_norm, dtype=torch.float32),
                "gt_score_map": torch.from_numpy(heatmap),
                "is_occluded": torch.tensor(1.0 if s_vis < self.clean_vis_thresh else 0.0, dtype=torch.float32),
            }

        raise RuntimeError("Failed to load a valid training pair after 10 attempts; verify image files exist.")
