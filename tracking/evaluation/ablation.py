"""Headless 5-preset ablation benchmark exporting structured JSON/CSV and a single track run-<N>.log."""

import argparse
import csv
import gc
import json
import logging
from pathlib import Path
import re
import time
from typing import Any, Optional

import cv2
import torch

from trackingmamba.config.loader import PROJECT_ROOT, AppConfig, load_config
from trackingmamba.config.parser import add_common_cli_args
from trackingmamba.evaluation.benchmark import BenchmarkMeter, BenchmarkSummary, FrameRecord
from trackingmamba.exp.acceleration.async_io import AsyncVideoReader
from trackingmamba.exp.acceleration.precision import resolve_runtime_policy
from trackingmamba.inference.runtime import (
    configure_logging,
    get_peak_vram_mb,
    reset_peak_vram,
    select_device,
)
from trackingmamba.models.tracking_mamba import build_tracking_mamba
from trackingmamba.processing.preprocessor import to_rgb
from trackingmamba.tracker.engine import TrackingEngine
from trackingmamba.utils.labels import format_state_counts
from trackingmamba.utils.run_logger import RunLogger

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TrackingMamba 5-preset headless ablation benchmark.")
    add_common_cli_args(parser, default_config="configs/vim_small.toml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint override.")
    parser.add_argument("--tag", type=str, default=None, help="Optional run tag saved in JSON/CSV filenames and log.")
    parser.add_argument(
        "--video",
        type=str,
        default="../datasets/video/VIRAT_S_010204_05_000856_000890.mp4",
        help="Input video path.",
    )
    parser.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        default=[499.0, 303.0, 64.0, 119.0],
        metavar=("X", "Y", "W", "H"),
        help="Initial bounding box [x, y, w, h].",
    )
    parser.add_argument("--max-frames", type=int, default=150, help="Tracked frames per preset.")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup frames skipped in summary.")
    parser.add_argument("--device", type=str, default=None, help="Optional device override.")
    parser.add_argument("--bbox-tol", type=float, default=1e-3, help="Maximum box difference in pixels between optimized inference and the eager baseline.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="output/benchmarks/ablation",
        help="Directory for structured ablation JSON/CSV exports.",
    )
    return parser.parse_args()


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip().lower()).strip("_") or "run"


def _resolve_video(video_arg: str) -> Path:
    path = Path(video_arg)
    for candidate in (path, PROJECT_ROOT / path):
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"Video not found: {video_arg}")


def _resolve_out_dir(out_dir_arg: str) -> Path:
    path = Path(out_dir_arg)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _count_model_params(config: AppConfig) -> int:
    prev_level = logging.getLogger("trackingmamba.models.tracking_mamba").level
    logging.getLogger("trackingmamba.models.tracking_mamba").setLevel(logging.WARNING)
    try:
        model = build_tracking_mamba(config, torch.device("cpu"), load_weights=False)
        count = sum(p.numel() for p in model.parameters())
        del model
        return count
    finally:
        logging.getLogger("trackingmamba.models.tracking_mamba").setLevel(prev_level)


def _run_preset(
    preset_name: str,
    config: AppConfig,
    video_path: Path,
    init_bbox: list[float],
    max_frames: int,
) -> tuple[BenchmarkSummary, list[list[float]], dict[str, int], list[dict[str, Any]]]:
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()

    logger.info("=== Preset start: %s ===", preset_name)
    engine = TrackingEngine(config)
    meter = BenchmarkMeter(
        model_name=engine.model_name,
        num_params=engine.num_params,
        precision=engine.precision,
        gpu_name=engine.policy.short_gpu_name,
        warmup_frames=config.benchmark.warmup_frames,
        cuda_graph=engine.cuda_graph_active,
    )

    use_async = config.runtime.use_async_io
    reader: AsyncVideoReader | cv2.VideoCapture = (
        AsyncVideoReader(video_path) if use_async else cv2.VideoCapture(str(video_path))
    )
    if isinstance(reader, cv2.VideoCapture) and not reader.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    color_fmt = config.runtime.input_color_format
    boxes: list[list[float]] = []
    state_counts: dict[str, int] = {}
    frame_rows: list[dict[str, Any]] = []

    try:
        ok, frame0 = reader.read()
        if not ok or frame0 is None:
            raise RuntimeError("Failed to read initial frame 0.")
        engine.initialize(to_rgb(frame0, color_fmt), init_bbox)

        reset_peak_vram(engine.device)
        for frame_idx in range(1, max_frames + 1):
            t_read0 = time.perf_counter()
            ok, frame_bgr = reader.read()
            read_ms = (time.perf_counter() - t_read0) * 1000.0
            if not ok or frame_bgr is None:
                break

            t_conv0 = time.perf_counter()
            frame_rgb = to_rgb(frame_bgr, color_fmt)
            conv_ms = (time.perf_counter() - t_conv0) * 1000.0

            result = engine.track(frame_rgb, measure_timing=True)
            assert result.timings_ms is not None
            meter.cuda_graph = engine.cuda_graph_active

            boxes.append(result.bbox)
            state_counts[result.state] = state_counts.get(result.state, 0) + 1

            pre_ms = result.timings_ms.pre_ms + conv_ms
            gpu_ms = result.timings_ms.gpu_ms
            post_ms = result.timings_ms.post_ms
            total_ms = pre_ms + gpu_ms + post_ms + read_ms

            meter.record(
                FrameRecord(
                    total_ms=total_ms,
                    pre_ms=pre_ms,
                    gpu_ms=gpu_ms,
                    post_ms=post_ms,
                    io_ms=read_ms,
                    score=result.score,
                    skipped=result.skipped,
                    dt_z=result.dt_z,
                    state=result.state,
                    search_scale=result.search_scale,
                )
            )
            frame_rows.append(
                {
                    "preset": preset_name,
                    "frame_id": frame_idx,
                    "total_ms": total_ms,
                    "pre_ms": pre_ms,
                    "gpu_ms": gpu_ms,
                    "post_ms": post_ms,
                    "io_ms": read_ms,
                    "score": result.score,
                    "state": result.state,
                    "dt_z": result.dt_z,
                    "search_scale": result.search_scale,
                    "x": result.bbox[0],
                    "y": result.bbox[1],
                    "w": result.bbox[2],
                    "h": result.bbox[3],
                }
            )
    finally:
        if isinstance(reader, AsyncVideoReader):
            reader.stop()
        else:
            reader.release()

    summary = meter.summarize(peak_vram_mb=get_peak_vram_mb(engine.device))
    del engine
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()

    logger.info(
        "Preset done: %s | E2E=%.1f FPS | Infer=%.1f FPS | GPU=%.1f ms | Skip=%.1f%% | states=%s",
        preset_name,
        summary.e2e_fps,
        summary.pure_infer_fps,
        summary.avg_gpu_ms,
        summary.skip_pct,
        format_state_counts(state_counts),
    )
    print(f"\n[{preset_name}] states={format_state_counts(state_counts)}")
    print(summary.format_report())
    return summary, boxes, state_counts, frame_rows


def _format_table(rows: list[tuple[str, BenchmarkSummary]]) -> str:
    header = (
        f"{'Preset':<20} | {'Prec':<4} | {'CG':<3} | {'E2E FPS':>7} | {'Infer FPS':>9} | "
        f"{'GPU ms':>6} | {'P95 ms':>6} | {'VRAM MB':>7} | {'Skip %':>6} | {'AvgScr':>6}"
    )
    sep = "-" * len(header)
    lines = [sep, header, sep]
    for name, s in rows:
        cg = "ON" if s.cuda_graph else "OFF"
        lines.append(
            f"{name:<20} | {s.precision:<4} | {cg:<3} | {s.e2e_fps:>7.1f} | {s.pure_infer_fps:>9.1f} | "
            f"{s.avg_gpu_ms:>6.1f} | {s.p95_latency_ms:>6.1f} | {s.peak_vram_mb:>7.0f} | "
            f"{s.skip_pct:>6.1f} | {s.avg_score:>6.2f}"
        )
    lines.append(sep)
    return "\n".join(lines)


def _export_ablation_files(
    out_dir: Path,
    file_stem: str,
    summary_payload: dict[str, Any],
    results: list[tuple[str, BenchmarkSummary]],
    states_by_preset: dict[str, dict[str, int]],
) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{file_stem}.json"
    csv_path = out_dir / f"{file_stem}.csv"

    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2)

    fieldnames = [
        "tag",
        "preset",
        "model_name",
        "params_m",
        "checkpoint",
        "gpu_name",
        "precision",
        "cuda_graph",
        "measured_frames",
        "warmup_skipped",
        "e2e_fps",
        "pure_infer_fps",
        "avg_total_ms",
        "avg_pre_ms",
        "avg_gpu_ms",
        "avg_post_ms",
        "avg_io_ms",
        "p95_latency_ms",
        "peak_vram_mb",
        "avg_score",
        "min_score",
        "skip_pct",
        "avg_dt_z",
        "state_counts",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for preset_name, summary in results:
            row = {
                **summary.to_dict(),
                "tag": summary_payload.get("tag") or "",
                "preset": preset_name,
                "checkpoint": summary_payload.get("checkpoint", ""),
                "state_counts": json.dumps(states_by_preset[preset_name]),
            }
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    return json_path, csv_path


def main() -> int:
    args = parse_args()
    base_cfg = load_config(
        model_config_path=args.config,
        checkpoint_override=args.checkpoint,
        device_override=args.device,
        warmup_override=args.warmup,
        set_overrides=args.set_overrides,
    )
    configure_logging(base_cfg.runtime.log_level)

    video_path = _resolve_video(args.video)
    out_dir = _resolve_out_dir(args.out_dir)
    device = select_device(base_cfg.runtime.device)
    policy = resolve_runtime_policy(device, base_cfg.runtime.precision)
    num_params = _count_model_params(base_cfg)

    run_logger = RunLogger(
        logs_dir=base_cfg.paths.logs_dir,
        stage="track",
        timezone=base_cfg.logging.timezone,
        enabled=base_cfg.logging.enabled and not args.no_log_file,
        log_level=base_cfg.runtime.log_level,
        log_frames_mode=base_cfg.logging.log_frames_mode,
    )
    run_logger.write_header(
        config=base_cfg,
        policy=policy,
        device=device,
        num_params=num_params,
        script_name="trackingmamba.evaluation.ablation",
        video_path=video_path,
        init_bbox=list(args.bbox),
        max_frames=args.max_frames,
        warmup_frames=base_cfg.benchmark.warmup_frames,
    )

    presets: list[tuple[str, dict[str, Any]]] = [
        (
            "Eager baseline",
            dict(
                use_cuda_graph_override=False,
                use_z_cache_override=False,
                use_async_io_override=False,
                mamba_sensor_override=False,
                adaptive_skip_override=False,
                occlusion_guard_override=False,
            ),
        ),
        (
            "Optimized inference",
            dict(
                use_cuda_graph_override=True,
                use_z_cache_override=True,
                use_async_io_override=True,
                mamba_sensor_override=False,
                adaptive_skip_override=False,
                occlusion_guard_override=False,
            ),
        ),
        (
            "Occlusion recovery",
            dict(
                use_cuda_graph_override=True,
                use_z_cache_override=True,
                use_async_io_override=True,
                mamba_sensor_override=True,
                adaptive_skip_override=False,
                occlusion_guard_override=True,
            ),
        ),
        (
            "Frame skipping",
            dict(
                use_cuda_graph_override=True,
                use_z_cache_override=True,
                use_async_io_override=True,
                mamba_sensor_override=True,
                adaptive_skip_override=True,
                occlusion_guard_override=False,
            ),
        ),
        (
            "Recovery + skipping",
            dict(
                use_cuda_graph_override=True,
                use_z_cache_override=True,
                use_async_io_override=True,
                mamba_sensor_override=True,
                adaptive_skip_override=True,
                occlusion_guard_override=True,
            ),
        ),
    ]

    results: list[tuple[str, BenchmarkSummary]] = []
    boxes_by_preset: dict[str, list[list[float]]] = {}
    states_by_preset: dict[str, dict[str, int]] = {}
    all_frame_rows: list[dict[str, Any]] = []
    max_bbox_diff: Optional[float] = None
    parity_pass = False

    tag_label = args.tag or "ablation"
    file_stem = f"{_slug(tag_label)}_{_slug(base_cfg.model.name)}_{_slug(policy.short_gpu_name)}"

    try:
        for preset_name, overrides in presets:
            cfg = load_config(
                model_config_path=args.config,
                checkpoint_override=args.checkpoint,
                device_override=args.device,
                warmup_override=args.warmup,
                set_overrides=args.set_overrides,
                **overrides,
            )
            summary, boxes, state_counts, frame_rows = _run_preset(
                preset_name=preset_name,
                config=cfg,
                video_path=video_path,
                init_bbox=list(args.bbox),
                max_frames=args.max_frames,
            )
            results.append((preset_name, summary))
            boxes_by_preset[preset_name] = boxes
            states_by_preset[preset_name] = state_counts
            all_frame_rows.extend(frame_rows)

        baseline_boxes = boxes_by_preset["Eager baseline"]
        optimized_boxes = boxes_by_preset["Optimized inference"]
        assert len(baseline_boxes) == len(optimized_boxes) and len(baseline_boxes) > 0
        max_bbox_diff = max(
            max(abs(a - b) for a, b in zip(b0, b1)) for b0, b1 in zip(baseline_boxes, optimized_boxes)
        )
        parity_pass = max_bbox_diff < args.bbox_tol
        logger.info(
            "Optimized vs baseline parity: [%s] max_bbox_diff=%.8e px (tol < %.1e)",
            "PASS" if parity_pass else "FAIL",
            max_bbox_diff,
            args.bbox_tol,
        )

        print("\n==================== ABLATION COMPARISON TABLE =====================")
        print(_format_table(results))
        print(
            f"Optimized vs baseline parity: [{'PASS' if parity_pass else 'FAIL'}] "
            f"max_bbox_diff = {max_bbox_diff:.8e} px (tol < {args.bbox_tol:.1e})"
        )
    except KeyboardInterrupt:
        logger.warning("Interrupted by user (KeyboardInterrupt); finalizing ablation log.")
    finally:
        summary_payload: dict[str, Any] = {
            "tag": tag_label,
            "model_name": base_cfg.model.name,
            "backbone": base_cfg.model.backbone,
            "params_m": round(num_params / 1e6, 4),
            "checkpoint": base_cfg.model.checkpoint.name,
            "checkpoint_path": str(base_cfg.model.checkpoint),
            "gpu_name": policy.gpu_name,
            "short_gpu_name": policy.short_gpu_name,
            "precision": policy.precision_label,
            "has_tensor_cores": policy.has_tensor_cores,
            "video": video_path.name,
            "init_bbox": list(args.bbox),
            "max_frames": args.max_frames,
            "warmup": base_cfg.benchmark.warmup_frames,
            "optimized_vs_baseline_max_bbox_diff_px": max_bbox_diff,
            "optimized_vs_baseline_parity_pass": parity_pass,
            "presets": {
                name: {**summary.to_dict(), "state_counts": states_by_preset[name]}
                for name, summary in results
            },
        }
        if results:
            json_path, csv_path = _export_ablation_files(
                out_dir=out_dir,
                file_stem=file_stem,
                summary_payload=summary_payload,
                results=results,
                states_by_preset=states_by_preset,
            )
            logger.info("Exported ablation JSON/CSV: %s, %s", json_path, csv_path)
            print(f"Ablation JSON: {json_path.relative_to(PROJECT_ROOT) if json_path.is_relative_to(PROJECT_ROOT) else json_path}")
            print(f"Ablation CSV : {csv_path.relative_to(PROJECT_ROOT) if csv_path.is_relative_to(PROJECT_ROOT) else csv_path}")

        log_path = run_logger.finalize(
            summary_dict=summary_payload,
            frame_rows=all_frame_rows,
        )
        if log_path is not None:
            print(f"Log file     : {run_logger.display_path(base_cfg.paths.project_root)}")

    return 0 if parity_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
