"""Clean video inference CLI with live HUD, async I/O, and single-file sequential logging."""

import argparse
import logging
from pathlib import Path
import re
import time
from typing import Any, Optional

import cv2
import numpy as np

from trackingmamba.config.loader import PROJECT_ROOT, load_config
from trackingmamba.config.parser import add_common_cli_args
from trackingmamba.evaluation.benchmark import BenchmarkMeter, FrameRecord
from trackingmamba.evaluation.hud import HUDMetrics, TrackingHUD
from trackingmamba.exp.acceleration.async_io import AsyncVideoReader, AsyncVideoWriter
from trackingmamba.inference.runtime import configure_logging, get_peak_vram_mb, get_vram_mb, reset_peak_vram
from trackingmamba.processing.preprocessor import to_rgb
from trackingmamba.tracker.engine import TrackingEngine
from trackingmamba.utils.run_logger import RunLogger

logger = logging.getLogger(__name__)
_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TrackingMamba on a video with live HUD & benchmark summary.")
    add_common_cli_args(parser, default_config="configs/vim_small.toml")
    parser.add_argument("--video", type=str, default=None, help="Input video file path.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint override.")
    parser.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        default=None,
        metavar=("X", "Y", "W", "H"),
        help="Initial bounding box [x, y, w, h]. Prompts ROI selector if omitted.",
    )
    parser.add_argument("--save", action="store_true", help="Save tracked video and bbox txt to output_dir.")
    parser.add_argument("--tag", type=str, default=None, help="Optional run tag prefixing saved outputs and logged in summary JSON.")
    parser.add_argument("--no-display", action="store_true", help="Run headless without OpenCV display window.")
    parser.add_argument("--no-hud", action="store_true", help="Skip frame copying and OpenCV HUD drawing when paired with --no-display.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional limit on tracked frames.")
    parser.add_argument("--warmup", type=int, default=None, help="Override benchmark warmup frames.")
    parser.add_argument("--device", type=str, default=None, help="Override compute device (auto, cuda, cpu).")
    parser.add_argument("--precision", type=str, default=None, choices=("auto", "fp32", "fp16", "bf16"))
    parser.add_argument("--color-format", type=str, default=None, choices=("bgr", "rgb"))
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture/replay.")
    parser.add_argument("--no-z-cache", action="store_true", help="Disable template z token caching.")
    parser.add_argument("--no-async-io", action="store_true", help="Disable threaded AsyncVideoReader/Writer.")
    parser.add_argument("--no-sensor", action="store_true", help="Disable the Mamba time-step (delta_t) sensor.")
    parser.add_argument("--no-skip", action="store_true", help="Disable adaptive frame skipping.")
    parser.add_argument("--no-guard", action="store_true", help="Disable occlusion detection and recovery.")
    return parser.parse_args()


def _sanitize_tag(tag: Optional[str]) -> Optional[str]:
    if not tag:
        return None
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", tag.strip()).strip("_")
    return cleaned or None


def _resolve_video_path(video_arg: Optional[str], data_dir: Path) -> Path:
    if video_arg:
        candidate = Path(video_arg)
        for probe in (candidate, PROJECT_ROOT / candidate, data_dir / "video" / candidate):
            if probe.is_file():
                return probe.resolve()
        raise FileNotFoundError(f"Video file not found: {video_arg}")

    video_dir = data_dir / "video"
    if video_dir.is_dir():
        videos = sorted(p for p in video_dir.iterdir() if p.is_file() and p.suffix.lower() in _VIDEO_EXTS)
        if len(videos) == 1:
            return videos[0].resolve()
        if len(videos) > 1:
            names = ", ".join(p.name for p in videos)
            raise ValueError(f"Multiple videos in {video_dir}; specify --video <path>. Found: {names}")
    raise FileNotFoundError("No video specified via --video and no single default video found in data_dir/video.")


def _select_roi(window_name: str, frame: np.ndarray) -> list[float]:
    prompt_frame = frame.copy()
    cv2.putText(
        prompt_frame,
        "Select target ROI and press ENTER",
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    x, y, w, h = cv2.selectROI(window_name, prompt_frame, fromCenter=False, showCrosshair=True)
    if w <= 0 or h <= 0:
        raise RuntimeError("ROI selection cancelled or empty bounding box selected.")
    return [float(x), float(y), float(w), float(h)]


def main() -> int:
    args = parse_args()
    config = load_config(
        model_config_path=args.config,
        checkpoint_override=args.checkpoint,
        device_override=args.device,
        warmup_override=args.warmup,
        precision_override=args.precision,
        use_cuda_graph_override=False if args.no_cuda_graph else None,
        use_z_cache_override=False if args.no_z_cache else None,
        use_async_io_override=False if args.no_async_io else None,
        input_color_format_override=args.color_format,
        mamba_sensor_override=False if args.no_sensor else None,
        adaptive_skip_override=False if args.no_skip else None,
        occlusion_guard_override=False if args.no_guard else None,
        set_overrides=args.set_overrides,
    )
    configure_logging(config.runtime.log_level)

    video_path = _resolve_video_path(args.video, config.paths.data_dir)
    engine = TrackingEngine(config)
    hud = TrackingHUD(visible=config.hud.enabled)
    meter = BenchmarkMeter(
        model_name=engine.model_name,
        num_params=engine.num_params,
        precision=engine.precision,
        gpu_name=engine.policy.short_gpu_name,
        warmup_frames=config.benchmark.warmup_frames,
        cuda_graph=engine.cuda_graph_active,
    )

    run_logger = RunLogger(
        logs_dir=config.paths.logs_dir,
        stage="track",
        timezone=config.logging.timezone,
        enabled=config.logging.enabled and not args.no_log_file,
        log_level=config.runtime.log_level,
        log_frames_mode=config.logging.log_frames_mode,
    )

    use_async = config.runtime.use_async_io
    reader: AsyncVideoReader | cv2.VideoCapture
    if use_async:
        reader = AsyncVideoReader(video_path)
        fps, frame_w, frame_h = reader.fps, reader.width, reader.height
    else:
        reader = cv2.VideoCapture(str(video_path))
        if not reader.isOpened():
            raise RuntimeError(f"Failed to open video file: {video_path}")
        fps = float(reader.get(cv2.CAP_PROP_FPS) or 30.0)
        frame_w = int(reader.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(reader.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer: Optional[AsyncVideoWriter | cv2.VideoWriter] = None
    output_boxes: list[list[int]] = []
    frame_rows: list[dict[str, Any]] = []
    state_counts: dict[str, int] = {}
    init_bbox: Optional[list[float]] = None
    display_name = f"TrackingMamba | {engine.model_name}"
    color_fmt = config.runtime.input_color_format
    header_written = False

    try:
        ok, frame0 = reader.read()
        if not ok or frame0 is None:
            raise RuntimeError(f"Failed to read initial frame from {video_path}")

        if not args.no_display:
            cv2.namedWindow(display_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(display_name, 960, 720)
            cv2.imshow(display_name, frame0)

        if args.bbox is not None:
            init_bbox = [float(v) for v in args.bbox]
        elif not args.no_display:
            init_bbox = _select_roi(display_name, frame0)
        else:
            raise ValueError("--bbox X Y W H is required when running with --no-display.")

        run_logger.write_header(
            config=config,
            policy=engine.policy,
            device=engine.device,
            num_params=engine.num_params,
            script_name="trackingmamba.tracker.video",
            video_path=video_path,
            init_bbox=init_bbox,
            max_frames=args.max_frames,
            warmup_frames=config.benchmark.warmup_frames,
        )
        header_written = True
        logger.info(
            "Starting video tracking | video=%s | init_bbox=%s | max_frames=%s",
            video_path.name,
            [round(v, 1) for v in init_bbox],
            args.max_frames,
        )

        engine.initialize(to_rgb(frame0, color_fmt), init_bbox)
        output_boxes.append([int(round(v)) for v in init_bbox])

        clean_tag = _sanitize_tag(args.tag)
        save_prefix = f"{clean_tag}_{video_path.stem}" if clean_tag else video_path.stem
        if not args.no_display:
            display_mode = "live"
        elif args.no_hud:
            display_mode = "headless_pure"
        else:
            display_mode = "headless_hud"
        pure_headless = display_mode == "headless_pure"

        if args.save:
            config.paths.output_dir.mkdir(parents=True, exist_ok=True)
            out_video_path = config.paths.output_dir / f"{save_prefix}_tracked.mp4"
            if use_async:
                writer = AsyncVideoWriter(out_video_path, fps=fps, frame_size=(frame_w, frame_h))
            else:
                writer = cv2.VideoWriter(
                    str(out_video_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (frame_w, frame_h),
                )

        reset_peak_vram(engine.device)
        tracked_count = 0

        while args.max_frames is None or tracked_count < args.max_frames:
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
            tracked_count += 1
            output_boxes.append([int(round(v)) for v in result.bbox])
            state_counts[result.state] = state_counts.get(result.state, 0) + 1

            pre_ms = result.timings_ms.pre_ms + conv_ms
            gpu_ms = result.timings_ms.gpu_ms
            post_ms = result.timings_ms.post_ms
            step_ms = pre_ms + gpu_ms + post_ms

            t_io0 = time.perf_counter()
            key = -1
            if not pure_headless:
                frame_disp = frame_bgr.copy()
                hud.draw_bbox(frame_disp, result.bbox, state=result.state)

                live_e2e_fps = meter.live_e2e_fps if meter.total_frames > 0 else (
                    1000.0 / (step_ms + read_ms) if (step_ms + read_ms) > 0 else 0.0
                )
                live_infer_ms = meter.live_infer_ms if meter.live_infer_ms > 0.0 else gpu_ms
                live_infer_fps = 1000.0 / live_infer_ms if live_infer_ms > 0.0 else 0.0

                hud.draw(
                    frame_disp,
                    HUDMetrics(
                        model_name=engine.model_name,
                        precision=engine.precision,
                        e2e_fps=live_e2e_fps,
                        infer_fps=live_infer_fps,
                        infer_ms=live_infer_ms,
                        score=result.score,
                        state=result.state,
                        vram_mb=get_vram_mb(engine.device),
                        skip_pct=meter.live_skip_pct,
                        search_scale=result.search_scale,
                        cuda_graph=engine.cuda_graph_active,
                        dt_z=result.dt_z,
                    ),
                )

                if writer is not None:
                    writer.write(frame_disp)

                if not args.no_display:
                    cv2.imshow(display_name, frame_disp)
                    key = cv2.waitKey(1) & 0xFF
            elif writer is not None:
                writer.write(frame_bgr)

            out_io_ms = (time.perf_counter() - t_io0) * 1000.0
            io_ms = read_ms + out_io_ms
            total_ms = step_ms + io_ms

            meter.record(
                FrameRecord(
                    total_ms=total_ms,
                    pre_ms=pre_ms,
                    gpu_ms=gpu_ms,
                    post_ms=post_ms,
                    io_ms=io_ms,
                    score=result.score,
                    skipped=result.skipped,
                    dt_z=result.dt_z,
                    state=result.state,
                    search_scale=result.search_scale,
                )
            )
            frame_rows.append(
                {
                    "frame_id": tracked_count,
                    "total_ms": total_ms,
                    "pre_ms": pre_ms,
                    "gpu_ms": gpu_ms,
                    "post_ms": post_ms,
                    "io_ms": io_ms,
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

            if key in (ord("q"), 27):
                logger.info("User quit requested at frame %d.", tracked_count)
                break
            if key == ord("h"):
                visible = hud.toggle()
                logger.info("HUD visibility toggled: %s", visible)
            elif key == ord("r") and not args.no_display:
                new_bbox = _select_roi(display_name, frame_bgr)
                engine.initialize(to_rgb(frame_bgr, color_fmt), new_bbox)
                output_boxes[-1] = [int(round(v)) for v in new_bbox]
                logger.info("Tracker reset via [r] at frame %d | bbox=%s", tracked_count, [round(v, 1) for v in new_bbox])

        if args.save and output_boxes:
            bbox_path = config.paths.output_dir / f"{save_prefix}_bboxes.txt"
            np.savetxt(str(bbox_path), np.array(output_boxes, dtype=int), delimiter="\t", fmt="%d")
            logger.info("Saved tracked video & boxes (%s) to %s", save_prefix, config.paths.output_dir)
    except KeyboardInterrupt:
        logger.warning("Interrupted by user (KeyboardInterrupt); finalizing run log.")
    finally:
        if isinstance(reader, AsyncVideoReader):
            reader.stop()
        else:
            reader.release()
        if isinstance(writer, AsyncVideoWriter):
            writer.stop()
        elif writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

        if not args.no_display:
            final_display_mode = "live"
        elif args.no_hud:
            final_display_mode = "headless_pure"
        else:
            final_display_mode = "headless_hud"

        summary_payload: dict[str, Any]
        if meter.total_frames > 0:
            summary = meter.summarize(peak_vram_mb=get_peak_vram_mb(engine.device))
            summary_payload = {
                **summary.to_dict(),
                "tag": args.tag,
                "display_mode": final_display_mode,
                "video": video_path.name,
                "init_bbox": init_bbox,
                "state_counts": state_counts,
            }
            logger.info("Run finished | frames=%d | E2E=%.1f FPS | Infer=%.1f FPS", meter.total_frames, summary.e2e_fps, summary.pure_infer_fps)
            print("\n" + summary.format_report())
        else:
            summary_payload = {
                "tag": args.tag,
                "display_mode": final_display_mode,
                "video": video_path.name,
                "init_bbox": init_bbox,
                "measured_frames": 0,
                "state_counts": state_counts,
            }

        if not header_written:
            run_logger.write_header(
                config=config,
                policy=engine.policy,
                device=engine.device,
                num_params=engine.num_params,
                script_name="trackingmamba.tracker.video",
                video_path=video_path,
                init_bbox=init_bbox,
                max_frames=args.max_frames,
                warmup_frames=config.benchmark.warmup_frames,
            )

        log_path = run_logger.finalize(
            summary_dict=summary_payload,
            frame_rows=frame_rows,
        )
        if log_path is not None:
            print(f"Log file: {run_logger.display_path(config.paths.project_root)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
