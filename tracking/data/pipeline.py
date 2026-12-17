"""Filtering, leakage-free sequence splitting, diagnostics, and manifest serialization."""

from dataclasses import dataclass
from datetime import datetime
import json
import logging
import math
from pathlib import Path
import random
from typing import Any, Optional, Sequence

import numpy as np

from trackingmamba.config.pipeline_configs import OcclusionBucketsConfig, PrepareConfig, PrepareFilterConfig
from trackingmamba.data.scanners import RawTrack, scan_source

logger = logging.getLogger(__name__)


@dataclass
class SourceStats:
    """Filtering and occlusion statistics for one dataset source or split."""

    name: str
    raw_seqs: int
    kept_seqs: int
    raw_tracks: int
    kept_tracks: int
    raw_frames: int
    kept_frames: int
    clean_frames: int
    partial_occ_frames: int
    heavy_occ_frames: int
    box_w_p50: float
    box_h_p50: float
    area_ratio_p50: float
    aspect_p50: float


@dataclass
class PrepareReport:
    """Structured output returned by `run_prepare_pipeline` for terminal & RunLogger reporting."""

    train_manifest_path: Optional[Path]
    val_manifest_path: Optional[Path]
    test_manifest_path: Optional[Path]
    train_sequences: list[str]
    val_sequences: list[str]
    test_sequences: list[str]
    source_stats: list[SourceStats]
    split_stats: list[SourceStats]
    bbox_quantiles: dict[str, dict[str, float]]
    dry_run: bool


def _classify_occ_bucket(vis: float, buckets: OcclusionBucketsConfig) -> str:
    if vis >= buckets.clean_min_vis:
        return "clean"
    if vis >= buckets.partial_min_vis:
        return "partial_occ"
    return "heavy_occ"


def _clip_xywh(box: Sequence[float], img_w: int, img_h: int) -> tuple[float, float, float, float]:
    x, y, w, h = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    x1 = max(0.0, min(float(img_w), x))
    y1 = max(0.0, min(float(img_h), y))
    x2 = max(0.0, min(float(img_w), x + w))
    y2 = max(0.0, min(float(img_h), y + h))
    return x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)


def _filter_track(
    track: RawTrack,
    flt: PrepareFilterConfig,
    buckets: OcclusionBucketsConfig,
    apply_visibility_filter: bool = True,
) -> Optional[dict[str, Any]]:
    """Filter invalid/tiny/heavily-occluded frames and convert to compact manifest track dict."""
    img_area = float(max(1, track.img_width * track.img_height))
    kept_frames: list[int] = []
    kept_boxes: list[list[float]] = []
    kept_vis: list[float] = []
    occ_counts = {"clean": 0, "partial_occ": 0, "heavy_occ": 0}

    for frame_id, box, vis in zip(track.frames, track.boxes, track.visibility):
        if len(box) < 4 or not all(math.isfinite(v) for v in box) or not math.isfinite(vis):
            continue
        vis_clamped = max(0.0, min(1.0, float(vis)))
        if apply_visibility_filter and not (flt.min_visibility <= vis_clamped <= flt.max_visibility):
            continue

        x1, y1, w, h = _clip_xywh(box, track.img_width, track.img_height)
        if apply_visibility_filter:
            if w < flt.min_box_w or h < flt.min_box_h:
                continue
            if (w * h) / img_area < flt.min_box_area_ratio:
                continue
        else:
            # For test splits preserve full sequence coverage while dropping empty/corrupt boxes
            if w <= 1.0 or h <= 1.0:
                continue

        kept_frames.append(int(frame_id))
        kept_boxes.append([round(x1, 1), round(y1, 1), round(w, 1), round(h, 1)])
        kept_vis.append(round(vis_clamped, 3))
        occ_counts[_classify_occ_bucket(vis_clamped, buckets)] += 1

    if len(kept_frames) < flt.min_seq_len:
        return None

    has_occlusion = (occ_counts["partial_occ"] + occ_counts["heavy_occ"]) > 0
    if occ_counts["heavy_occ"] > 0:
        dominant_bucket = "heavy_occ"
    elif occ_counts["partial_occ"] > 0:
        dominant_bucket = "partial_occ"
    else:
        dominant_bucket = "clean"

    return {
        "track_uid": track.track_uid,
        "source": track.source,
        "sequence_id": track.sequence_id,
        "img_dir": track.img_dir,
        "img_fmt": track.img_fmt,
        "img_width": track.img_width,
        "img_height": track.img_height,
        "fps": track.fps,
        "frames": kept_frames,
        "boxes": kept_boxes,
        "visibility": kept_vis,
        "has_occlusion": has_occlusion,
        "occ_bucket": dominant_bucket,
        "occ_counts": occ_counts,
    }


def _compute_stats(
    name: str,
    tracks: Sequence[dict[str, Any]],
    buckets: OcclusionBucketsConfig,
    raw_seqs: int = 0,
    raw_tracks: int = 0,
    raw_frames: int = 0,
) -> SourceStats:
    widths: list[float] = []
    heights: list[float] = []
    areas: list[float] = []
    aspects: list[float] = []
    clean = partial_occ = heavy_occ = 0
    seq_ids: set[str] = set()
    kept_frames = 0

    for t in tracks:
        seq_ids.add(f"{t['source']}/{t['sequence_id']}")
        img_area = float(max(1, t["img_width"] * t["img_height"]))
        for box, vis in zip(t["boxes"], t["visibility"]):
            w, h = float(box[2]), float(box[3])
            widths.append(w)
            heights.append(h)
            areas.append((w * h) / img_area)
            aspects.append(h / max(1.0, w))
            b = _classify_occ_bucket(float(vis), buckets)
            if b == "clean":
                clean += 1
            elif b == "partial_occ":
                partial_occ += 1
            else:
                heavy_occ += 1
            kept_frames += 1

    def _p50(vals: list[float]) -> float:
        return float(np.percentile(vals, 50)) if vals else 0.0

    return SourceStats(
        name=name,
        raw_seqs=raw_seqs if raw_seqs > 0 else len(seq_ids),
        kept_seqs=len(seq_ids),
        raw_tracks=raw_tracks if raw_tracks > 0 else len(tracks),
        kept_tracks=len(tracks),
        raw_frames=raw_frames if raw_frames > 0 else kept_frames,
        kept_frames=kept_frames,
        clean_frames=clean,
        partial_occ_frames=partial_occ,
        heavy_occ_frames=heavy_occ,
        box_w_p50=_p50(widths),
        box_h_p50=_p50(heights),
        area_ratio_p50=_p50(areas),
        aspect_p50=_p50(aspects),
    )


def _compute_bbox_quantiles(tracks: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    widths: list[float] = []
    heights: list[float] = []
    areas: list[float] = []
    aspects: list[float] = []
    for t in tracks:
        img_area = float(max(1, t["img_width"] * t["img_height"]))
        for box in t["boxes"]:
            w, h = float(box[2]), float(box[3])
            widths.append(w)
            heights.append(h)
            areas.append((w * h) / img_area)
            aspects.append(h / max(1.0, w))

    def _q(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"p10": 0.0, "p50": 0.0, "p90": 0.0}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "p10": round(float(np.percentile(arr, 10)), 5),
            "p50": round(float(np.percentile(arr, 50)), 5),
            "p90": round(float(np.percentile(arr, 90)), 5),
        }

    return {
        "width_px": _q(widths),
        "height_px": _q(heights),
        "area_ratio": _q(areas),
        "aspect_h_over_w": _q(aspects),
    }


def _split_by_sequence(
    tracks: Sequence[dict[str, Any]],
    val_split_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[str]]:
    """Deterministically split tracks into train/val strictly by sequence_id (frame-budget balanced per source)."""
    by_source_seq_frames: dict[str, dict[str, int]] = {}
    for t in tracks:
        src_map = by_source_seq_frames.setdefault(t["source"], {})
        src_map[t["sequence_id"]] = src_map.get(t["sequence_id"], 0) + len(t["frames"])

    rng = random.Random(seed)
    train_seq_keys: set[tuple[str, str]] = set()
    val_seq_keys: set[tuple[str, str]] = set()

    for source in sorted(by_source_seq_frames):
        seq_frames = by_source_seq_frames[source]
        seqs = sorted(seq_frames)
        rng.shuffle(seqs)

        if len(seqs) <= 1 or val_split_ratio <= 0.0:
            val_set: set[str] = set()
        else:
            total_f = sum(seq_frames.values())
            target_val_f = total_f * val_split_ratio
            if len(seqs) <= 16:
                # Exact subset selection minimizing frame-share deviation from val_split_ratio
                best_mask = 1
                best_err = float("inf")
                best_count_diff = 10**9
                target_n = max(1, min(len(seqs) - 1, int(round(len(seqs) * val_split_ratio))))
                n = len(seqs)
                for mask in range(1, (1 << n) - 1):
                    subset_f = sum(seq_frames[seqs[i]] for i in range(n) if (mask >> i) & 1)
                    err = abs(subset_f - target_val_f)
                    cnt_diff = abs(bin(mask).count("1") - target_n)
                    if (err < best_err - 1e-6) or (abs(err - best_err) <= 1e-6 and cnt_diff < best_count_diff):
                        best_err = err
                        best_count_diff = cnt_diff
                        best_mask = mask
                val_set = {seqs[i] for i in range(n) if (best_mask >> i) & 1}
            else:
                val_set = set()
                acc_f = 0
                for seq_id in seqs[:-1]:
                    if not val_set or abs((acc_f + seq_frames[seq_id]) - target_val_f) < abs(acc_f - target_val_f):
                        val_set.add(seq_id)
                        acc_f += seq_frames[seq_id]

        for seq_id in seqs:
            if seq_id in val_set:
                val_seq_keys.add((source, seq_id))
            else:
                train_seq_keys.add((source, seq_id))

    assert train_seq_keys.isdisjoint(val_seq_keys), "Sequence leakage detected between train and val splits!"

    train_tracks = [t for t in tracks if (t["source"], t["sequence_id"]) in train_seq_keys]
    val_tracks = [t for t in tracks if (t["source"], t["sequence_id"]) in val_seq_keys]
    train_seq_names = sorted(f"{s}/{q}" for s, q in train_seq_keys)
    val_seq_names = sorted(f"{s}/{q}" for s, q in val_seq_keys)
    return train_tracks, val_tracks, train_seq_names, val_seq_names


def _write_manifest(path: Path, split_name: str, tracks: Sequence[dict[str, Any]], cfg: PrepareConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sources = sorted({t["source"] for t in tracks})
    sequences = sorted({f"{t['source']}/{t['sequence_id']}" for t in tracks})
    total_frames = sum(len(t["frames"]) for t in tracks)
    payload = {
        "schema_version": 1,
        "split": split_name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "sources": sources,
        "sequences": sequences,
        "num_sequences": len(sequences),
        "num_tracks": len(tracks),
        "num_frames": total_frames,
        "filter": {
            "min_visibility": cfg.filter.min_visibility,
            "max_visibility": cfg.filter.max_visibility,
            "min_box_w": cfg.filter.min_box_w,
            "min_box_h": cfg.filter.min_box_h,
            "min_box_area_ratio": cfg.filter.min_box_area_ratio,
            "min_seq_len": cfg.filter.min_seq_len,
        },
        "tracks": list(tracks),
    }
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))


def run_prepare_pipeline(cfg: PrepareConfig, dry_run: bool = False) -> PrepareReport:
    """Execute full data scanning, filtering, sequence-level splitting, and manifest export."""
    source_stats: list[SourceStats] = []
    train_val_tracks: list[dict[str, Any]] = []
    test_tracks: list[dict[str, Any]] = []

    for src in cfg.datasets.train_val_sources:
        raw_tracks = scan_source(cfg.paths.data_dir, cfg.datasets.raw_subdir, src)
        raw_seqs = len({t.sequence_id for t in raw_tracks})
        raw_frames = sum(len(t.frames) for t in raw_tracks)
        kept = []
        for rt in raw_tracks:
            ft = _filter_track(rt, cfg.filter, cfg.occlusion_buckets, apply_visibility_filter=True)
            if ft is not None:
                kept.append(ft)
        train_val_tracks.extend(kept)
        source_stats.append(
            _compute_stats(
                name=src,
                tracks=kept,
                buckets=cfg.occlusion_buckets,
                raw_seqs=raw_seqs,
                raw_tracks=len(raw_tracks),
                raw_frames=raw_frames,
            )
        )

    for src in cfg.datasets.test_sources:
        raw_tracks = scan_source(cfg.paths.data_dir, cfg.datasets.raw_subdir, src)
        raw_seqs = len({t.sequence_id for t in raw_tracks})
        raw_frames = sum(len(t.frames) for t in raw_tracks)
        kept = []
        for rt in raw_tracks:
            ft = _filter_track(rt, cfg.filter, cfg.occlusion_buckets, apply_visibility_filter=False)
            if ft is not None:
                kept.append(ft)
        test_tracks.extend(kept)
        source_stats.append(
            _compute_stats(
                name=f"{src} (test)",
                tracks=kept,
                buckets=cfg.occlusion_buckets,
                raw_seqs=raw_seqs,
                raw_tracks=len(raw_tracks),
                raw_frames=raw_frames,
            )
        )

    if not train_val_tracks:
        raise RuntimeError(
            f"No valid training/validation tracks remained after filtering in {cfg.paths.data_dir}. "
            "Check dataset paths and [filter] thresholds."
        )

    train_tracks, val_tracks, train_seqs, val_seqs = _split_by_sequence(
        train_val_tracks,
        val_split_ratio=cfg.split.val_split_ratio,
        seed=cfg.split.seed,
    )
    test_seqs = sorted({f"{t['source']}/{t['sequence_id']}" for t in test_tracks})

    split_stats = [
        _compute_stats("train", train_tracks, cfg.occlusion_buckets),
        _compute_stats("val", val_tracks, cfg.occlusion_buckets),
        _compute_stats("test", test_tracks, cfg.occlusion_buckets),
    ]
    bbox_quantiles = _compute_bbox_quantiles(train_tracks + val_tracks)

    train_path = cfg.paths.output_manifest_dir / "train_person.json"
    val_path = cfg.paths.output_manifest_dir / "val_person.json"
    test_path = cfg.paths.output_manifest_dir / "test_person.json"

    if not dry_run:
        _write_manifest(train_path, "train", train_tracks, cfg)
        _write_manifest(val_path, "val", val_tracks, cfg)
        if test_tracks:
            _write_manifest(test_path, "test", test_tracks, cfg)
        logger.info(
            "Wrote manifests to %s | train=%d tracks | val=%d tracks | test=%d tracks",
            cfg.paths.output_manifest_dir,
            len(train_tracks),
            len(val_tracks),
            len(test_tracks),
        )
    else:
        logger.info("Dry run enabled; skipped writing manifest JSON files.")
        train_path = val_path = test_path = None

    logger.info("Train sequences (%d): %s", len(train_seqs), train_seqs)
    logger.info("Val sequences   (%d): %s", len(val_seqs), val_seqs)
    logger.info("Test sequences  (%d): %s", len(test_seqs), test_seqs)

    return PrepareReport(
        train_manifest_path=train_path,
        val_manifest_path=val_path,
        test_manifest_path=test_path if test_tracks else None,
        train_sequences=train_seqs,
        val_sequences=val_seqs,
        test_sequences=test_seqs,
        source_stats=source_stats,
        split_stats=split_stats,
        bbox_quantiles=bbox_quantiles,
        dry_run=dry_run,
    )
