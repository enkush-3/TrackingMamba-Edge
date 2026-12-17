"""Quantitative Single-Object Tracking (SOT) One-Pass Evaluator on LaSOT Person test manifest."""

import argparse
from contextlib import contextmanager
import csv
from datetime import datetime
import json
import logging
from pathlib import Path
import re
import shlex
import sys
from threading import RLock
import time
import traceback
from typing import Any, Optional
from zoneinfo import ZoneInfo

import cv2
import numpy as np

from trackingmamba.config.loader import AppConfig, PROJECT_ROOT, load_config, render_compact_config
from trackingmamba.config.parser import add_common_cli_args
from trackingmamba.evaluation.metrics import SequenceEvalResult, aggregate_sot_results, evaluate_sequence
from trackingmamba.tracker.engine import TrackingEngine
from trackingmamba.processing.preprocessor import to_rgb
from trackingmamba.utils.run_logger import format_markdown_table
from trackingmamba.inference.runtime import configure_logging, get_peak_vram_mb, reset_peak_vram


class _Tee:
    def __init__(self, console, log_file, lock):
        self.console = console
        self.log_file = log_file
        self.lock = lock

    def write(self, text):
        with self.lock:
            self.console.write(text)
            self.log_file.write(text)
            self.log_file.flush()
        return len(text)

    def flush(self):
        with self.lock:
            self.console.flush()
            self.log_file.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


@contextmanager
def terminal_log(logs_dir: Path, timezone: str, enabled: bool = True):
    """Save stdout, stderr, logging, and failures to a unique evaluation log."""
    if not enabled:
        yield None
        return

    tz = ZoneInfo(timezone)
    started = datetime.now(tz)
    day_dir = logs_dir / "test" / started.strftime("%Y-%m") / started.strftime("%d")
    day_dir.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        log_path = day_dir / f"run-{number}.log"
        try:
            log_file = log_path.open("x", encoding="utf-8")
            break
        except FileExistsError:
            number += 1

    stdout, stderr = sys.stdout, sys.stderr
    lock = RLock()
    out_tee = _Tee(stdout, log_file, lock)
    err_tee = _Tee(stderr, log_file, lock)
    # Existing console handlers may have been configured before redirection.
    handlers = []
    for handler in logging.getLogger().handlers:
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
            if handler.stream is stdout or handler.stream is stderr:
                handlers.append((handler, handler.stream))
                handler.setStream(out_tee if handler.stream is stdout else err_tee)
    sys.stdout, sys.stderr = out_tee, err_tee
    status = "FAILED"
    try:
        print(f"Log file: {log_path}")
        print(f"Started: {started.isoformat()} | timezone={timezone}")
        print(f"Command: {shlex.join([sys.executable, '-m', 'trackingmamba.evaluation.evaluate', *sys.argv[1:]])}")
        print(f"Working directory: {Path.cwd()}")
        yield log_path
        status = "SUCCESS"
    except BaseException as exc:
        status = "INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED"
        # The caller prints the traceback to the terminal after streams restore.
        with lock:
            traceback.print_exc(file=log_file)
        raise
    finally:
        print(f"\nFinished: {datetime.now(tz).isoformat()} | Status: {status}")
        sys.stdout, sys.stderr = stdout, stderr
        # Restore handlers created while capture was active as well.
        for handler in logging.getLogger().handlers:
            if isinstance(handler, logging.StreamHandler):
                if handler.stream is out_tee:
                    handler.setStream(stdout)
                elif handler.stream is err_tee:
                    handler.setStream(stderr)
        for handler, stream in handlers:
            handler.setStream(stream)
        log_file.close()


logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run SOT One-Pass Evaluation (OPE) on LaSOT Person manifest.")
    add_common_cli_args(parser, default_config="configs/vim_small.toml")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint override.")
    parser.add_argument("--tag", type=str, default=None, help="Run tag for output filenames (auto-derived if omitted).")
    parser.add_argument(
        "--manifest",
        type=str,
        default="data/manifests/test_person.json",
        help="Prepared test manifest JSON path.",
    )
    parser.add_argument(
        "--sequences",
        type=str,
        nargs="+",
        default=None,
        help="Optional subset of sequence IDs to evaluate (e.g. person-4 person-8).",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Optional per-sequence frame cap for smoke tests.")
    parser.add_argument("--device", type=str, default=None, help="Override compute device (auto, cuda, cpu).")
    parser.add_argument("--precision", type=str, default=None, choices=("auto", "fp32", "fp16", "bf16"))
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture/replay.")
    parser.add_argument("--no-sensor", action="store_true", help="Disable the Mamba time-step (delta_t) sensor.")
    parser.add_argument("--no-guard", action="store_true", help="Disable occlusion detection and recovery.")
    skip_group = parser.add_mutually_exclusive_group()
    skip_group.add_argument("--no-skip", action="store_true", help="Force adaptive frame skipping OFF.")
    skip_group.add_argument("--skip", action="store_true", help="Force adaptive frame skipping ON.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="output/benchmarks/sot_eval",
        help="Output directory for <tag>_summary.json and <tag>_per_seq.csv.",
    )
    return parser.parse_args()


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip().lower()).strip("_") or "sot_eval"


def _resolve_project_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p.resolve()
    cwd_p = Path.cwd() / p
    if cwd_p.exists():
        return cwd_p.resolve()
    return (PROJECT_ROOT / p).resolve()


def _read_binary_flags(path: Path, expected_len: int) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return None
    vals = [int(float(tok.strip())) for tok in text.replace("\n", ",").split(",") if tok.strip()]
    if len(vals) < expected_len:
        vals.extend([0] * (expected_len - len(vals)))
    return np.asarray(vals[:expected_len], dtype=np.int32)


def _load_contiguous_sequence(
    track: dict[str, Any],
    data_dir: Path,
) -> tuple[Path, str, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """Load full contiguous frame sequence (including full-occlusion frames) for faithful OPE."""
    img_dir = (data_dir / track["img_dir"]).resolve()
    seq_dir = img_dir.parent
    img_fmt = str(track.get("img_fmt", "{:08d}.jpg"))
    gt_path = seq_dir / "groundtruth.txt"

    if gt_path.is_file():
        boxes: list[list[float]] = []
        with gt_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                parts = raw.split(",") if "," in raw else raw.split()
                if len(parts) >= 4:
                    boxes.append([float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])])
        gt_arr = np.asarray(boxes, dtype=np.float64)
        full_occ = _read_binary_flags(seq_dir / "full_occlusion.txt", len(gt_arr))
        oov = _read_binary_flags(seq_dir / "out_of_view.txt", len(gt_arr))
        return img_dir, img_fmt, gt_arr, full_occ, oov

    # Fallback: use manifest arrays directly if raw groundtruth.txt is absent
    gt_arr = np.asarray(track["boxes"], dtype=np.float64)
    vis = np.asarray(track.get("visibility", [1.0] * len(gt_arr)), dtype=np.float64)
    full_occ = (vis <= 0.0).astype(np.int32)
    return img_dir, img_fmt, gt_arr, full_occ, None


def _evaluate_one_sequence(
    engine: TrackingEngine,
    track: dict[str, Any],
    data_dir: Path,
    color_fmt: str,
    max_frames: Optional[int],
) -> SequenceEvalResult:
    seq_id = str(track["sequence_id"])
    img_dir, img_fmt, gt_boxes, full_occ, oov = _load_contiguous_sequence(track, data_dir)

    total_n = len(gt_boxes)
    if max_frames is not None:
        total_n = min(total_n, max(2, int(max_frames)))
        gt_boxes = gt_boxes[:total_n]
        if full_occ is not None:
            full_occ = full_occ[:total_n]
        if oov is not None:
            oov = oov[:total_n]

    frame0_path = img_dir / img_fmt.format(1)
    frame0_bgr = cv2.imread(str(frame0_path))
    if frame0_bgr is None:
        raise FileNotFoundError(f"Failed to read initial frame: {frame0_path}")

    init_bbox = [float(v) for v in gt_boxes[0]]
    engine.initialize(to_rgb(frame0_bgr, color_fmt), init_bbox)

    pred_boxes = np.zeros((total_n, 4), dtype=np.float64)
    pred_boxes[0] = init_bbox

    total_times_ms: list[float] = []
    gpu_times_ms: list[float] = []
    state_counts: dict[str, int] = {}
    skipped_count = 0

    for idx in range(1, total_n):
        frame_path = img_dir / img_fmt.format(idx + 1)
        cap_before = engine.graph_capture_count
        t0 = time.perf_counter()
        img_bgr = cv2.imread(str(frame_path))
        if img_bgr is None:
            raise FileNotFoundError(f"Missing sequence frame: {frame_path}")
        frame_rgb = to_rgb(img_bgr, color_fmt)
        res = engine.track(frame_rgb, measure_timing=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        captured_now = engine.graph_capture_count > cap_before

        pred_boxes[idx] = res.bbox
        # Exclude the single one-time CUDA Graph capture frame from steady-state FPS/GPU timing
        if not captured_now:
            total_times_ms.append(elapsed_ms)
            if res.timings_ms is not None and not res.skipped:
                gpu_times_ms.append(res.timings_ms.gpu_ms)
        if res.skipped:
            skipped_count += 1
        state_counts[res.state] = state_counts.get(res.state, 0) + 1

    avg_total = float(np.mean(total_times_ms)) if total_times_ms else 0.0
    avg_gpu = float(np.mean(gpu_times_ms)) if gpu_times_ms else 0.0
    avg_fps = 1000.0 / avg_total if avg_total > 0.0 else 0.0
    infer_fps = 1000.0 / avg_gpu if avg_gpu > 0.0 else 0.0
    skip_pct = 100.0 * skipped_count / max(1, len(total_times_ms))

    seq_res = evaluate_sequence(
        sequence_id=seq_id,
        pred_boxes=pred_boxes,
        gt_boxes=gt_boxes,
        full_occlusion=full_occ,
        out_of_view=oov,
        avg_fps=avg_fps,
        pure_infer_fps=infer_fps,
        avg_gpu_ms=avg_gpu,
        skip_pct=skip_pct,
        state_counts=state_counts,
    )
    logger.info(
        "[%s] frames=%d | AUC=%.2f%% | PR@20=%.2f%% | NPR=%.2f%% | mIoU=%.2f%% | OP50=%.1f%% | FPS=%.1f (Infer=%.1f)",
        seq_id,
        seq_res.total_frames,
        seq_res.auc_pct,
        seq_res.pr20_pct,
        seq_res.npr_auc_pct,
        seq_res.mean_iou_pct,
        seq_res.op50_pct,
        seq_res.avg_fps,
        seq_res.pure_infer_fps,
    )
    return seq_res


def main() -> int:
    args = parse_args()
    skip_override: Optional[bool] = None
    if args.no_skip:
        skip_override = False
    elif args.skip:
        skip_override = True

    config = load_config(
        model_config_path=args.config,
        checkpoint_override=args.checkpoint,
        device_override=args.device,
        precision_override=args.precision,
        use_cuda_graph_override=False if args.no_cuda_graph else None,
        mamba_sensor_override=False if args.no_sensor else None,
        adaptive_skip_override=skip_override,
        occlusion_guard_override=False if args.no_guard else None,
        set_overrides=args.set_overrides,
    )
    with terminal_log(
        config.paths.logs_dir,
        config.logging.timezone,
        enabled=config.logging.enabled and not args.no_log_file,
    ) as log_path:
        configure_logging(config.runtime.log_level)
        logger.info("Evaluation config:\n%s", render_compact_config(config))
        return _run_evaluation(args, config, log_path)


def _run_evaluation(args: argparse.Namespace, config: AppConfig, log_path: Optional[Path]) -> int:

    manifest_path = _resolve_project_path(args.manifest)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Test manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tracks: list[dict[str, Any]] = manifest.get("tracks", [])
    if args.sequences:
        wanted = {s.strip() for s in args.sequences}
        tracks = [t for t in tracks if str(t.get("sequence_id", "")) in wanted]
    if not tracks:
        raise RuntimeError(f"No matching sequences found in {manifest_path} for filter={args.sequences}")

    logger.info("Starting SOT evaluation | manifest=%s | sequences=%d | max_frames=%s",
                manifest_path, len(tracks), args.max_frames)
    logger.info("Checkpoint: %s", config.model.checkpoint)

    engine = TrackingEngine(config)
    reset_peak_vram(engine.device)

    default_tag = (
        f"{_slug(config.model.name)}_"
        f"{'guard-on' if config.tracker.occlusion_guard.enabled else 'guard-off'}_"
        f"{'skip-on' if config.tracker.adaptive_skip.enabled else 'skip-off'}"
    )
    tag = _slug(args.tag) if args.tag else default_tag
    out_dir = Path(args.out_dir)
    out_dir = out_dir.resolve() if out_dir.is_absolute() else (PROJECT_ROOT / out_dir).resolve()

    t_all0 = time.perf_counter()
    seq_results: list[SequenceEvalResult] = []
    for track in tracks:
        seq_results.append(
            _evaluate_one_sequence(
                engine=engine,
                track=track,
                data_dir=config.paths.data_dir,
                color_fmt=config.runtime.input_color_format,
                max_frames=args.max_frames,
            )
        )
    elapsed_s = time.perf_counter() - t_all0
    peak_vram_mb = get_peak_vram_mb(engine.device)

    overall = aggregate_sot_results(seq_results)
    summary_payload = {
        "log_path": str(log_path) if log_path is not None else None,
        "tag": tag,
        "manifest": str(manifest_path.name),
        "model_name": config.model.name,
        "backbone": config.model.backbone,
        "params_m": round(engine.num_params / 1e6, 4),
        "checkpoint": config.model.checkpoint.name,
        "checkpoint_path": str(config.model.checkpoint),
        "gpu_name": engine.policy.gpu_name,
        "short_gpu_name": engine.policy.short_gpu_name,
        "precision": engine.precision,
        "cuda_graph": engine.cuda_graph_active,
        "sensor_enabled": config.mamba_sensor.enabled,
        "guard_enabled": config.tracker.occlusion_guard.enabled,
        "skip_enabled": config.tracker.adaptive_skip.enabled,
        "max_frames_cap": args.max_frames,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "elapsed_s": round(elapsed_s, 2),
        "overall": overall,
        "per_sequence": [r.to_summary_row() for r in seq_results],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_json_path = out_dir / f"{tag}_summary.json"
    per_seq_csv_path = out_dir / f"{tag}_per_seq.csv"
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    csv_rows = [r.to_summary_row() for r in seq_results]
    if csv_rows:
        fieldnames = list(csv_rows[0].keys())
        with per_seq_csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in csv_rows:
                row_copy = dict(row)
                row_copy["state_counts"] = json.dumps(row_copy["state_counts"])
                writer.writerow(row_copy)

    headers = ["Sequence", "Frames", "AUC%", "PR@20%", "NPR%", "mIoU%", "OP50%", "OP75%", "OccRec%", "FPS", "InferFPS"]
    right_align = set(headers[1:])
    table_rows = [
        [
            r.sequence_id,
            str(r.total_frames),
            f"{r.auc_pct:.2f}",
            f"{r.pr20_pct:.2f}",
            f"{r.npr_auc_pct:.2f}",
            f"{r.mean_iou_pct:.2f}",
            f"{r.op50_pct:.1f}",
            f"{r.op75_pct:.1f}",
            f"{r.post_occ_recovery_rate_pct:.1f}" if r.post_occ_recovery_rate_pct is not None else "-",
            f"{r.avg_fps:.1f}",
            f"{r.pure_infer_fps:.1f}",
        ]
        for r in seq_results
    ]
    table_rows.append(
        [
            "OVERALL",
            str(overall["total_frames"]),
            f"{overall['auc_pct']:.2f}",
            f"{overall['pr20_pct']:.2f}",
            f"{overall['npr_auc_pct']:.2f}",
            f"{overall['mean_iou_pct']:.2f}",
            f"{overall['op50_pct']:.1f}",
            f"{overall['op75_pct']:.1f}",
            f"{overall['post_occ_recovery_rate_pct']:.1f}" if overall["post_occ_recovery_rate_pct"] is not None else "-",
            f"{overall['avg_fps']:.1f}",
            f"{overall['pure_infer_fps']:.1f}",
        ]
    )

    print(f"\n==================== SOT OPE EVALUATION ({tag}) ====================")
    print(
        f"Model: {config.model.name} ({engine.num_params/1e6:.2f}M) | {config.model.checkpoint.name} | "
        f"{engine.policy.short_gpu_name} ({engine.precision}) | "
        f"guard={config.tracker.occlusion_guard.enabled} | skip={config.tracker.adaptive_skip.enabled}"
    )
    print(format_markdown_table(headers, table_rows, right_align=right_align))
    print(f"Peak VRAM    : {peak_vram_mb:.0f} MB | Elapsed: {elapsed_s:.1f}s")
    print(f"Summary JSON : {summary_json_path.relative_to(PROJECT_ROOT) if summary_json_path.is_relative_to(PROJECT_ROOT) else summary_json_path}")
    print(f"Per-Seq CSV  : {per_seq_csv_path.relative_to(PROJECT_ROOT) if per_seq_csv_path.is_relative_to(PROJECT_ROOT) else per_seq_csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
