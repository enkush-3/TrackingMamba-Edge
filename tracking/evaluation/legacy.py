"""Headless benchmark & parity reference wrapper for upstream TrackingMamba (run in Py3.10)."""

import argparse
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

import cv2
import numpy as np
import torch

from trackingmamba.config import PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="benchmark.sh upstream",
        description="Run upstream TrackingMamba headless to capture parity reference and speed baseline."
    )
    parser.add_argument("--upstream-root", type=str, default="../TrackingMamba-upstream", help="Path to a separate checkout of KustTeamWQW/TrackingMamba.")
    parser.add_argument(
        "--video",
        type=str,
        default="../datasets/video/VIRAT_S_050201_05_000890_000944.mp4",
        help="Input video path.",
    )
    parser.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        default=[1302.0, 454.0, 339.0, 485.0],
        metavar=("X", "Y", "W", "H"),
        help="Initial bounding box [x, y, w, h].",
    )
    parser.add_argument("--max-frames", type=int, default=150, help="Tracked frames after initialization.")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup frames skipped in benchmark summary.")
    parser.add_argument("--ref-frames", type=int, default=30, help="Initial frames written to upstream_ref.json.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="output/benchmarks/upstream",
        help="Output directory for upstream_ref.json and upstream_bench.json.",
    )
    parser.add_argument("--tracker-name", type=str, default="trackingmamba", help="Upstream tracker name.")
    parser.add_argument("--param-name", type=str, default="trackingmamba", help="Upstream parameter YAML name.")
    return parser.parse_args()


def _resolve_path(path_arg: str) -> Path:
    p = Path(path_arg)
    if p.is_absolute():
        return p.resolve()
    cwd_p = Path.cwd() / p
    if cwd_p.exists():
        return cwd_p.resolve()
    return (PROJECT_ROOT / p).resolve()


def _shorten_gpu(name: str) -> str:
    for prefix in ("NVIDIA GeForce ", "NVIDIA ", "GeForce "):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def main() -> int:
    args = parse_args()
    upstream_root = _resolve_path(args.upstream_root)
    video_path = _resolve_path(args.video)
    out_dir = Path(args.out_dir)
    out_dir = out_dir.resolve() if out_dir.is_absolute() else (PROJECT_ROOT / out_dir).resolve()

    if not (upstream_root / "lib/test/parameter" / f"{args.tracker_name}.py").is_file():
        raise FileNotFoundError(
            f"Expected an original KustTeamWQW/TrackingMamba checkout at {upstream_root}. "
            "Set --upstream-root to the checkout directory."
        )
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required to run upstream TrackingMamba.")

    # Import the original tracker from the separate upstream checkout.
    upstream_str = str(upstream_root)
    if upstream_str not in sys.path:
        sys.path.insert(0, upstream_str)

    import mamba_ssm  # noqa: E402
    from lib.test.evaluation.tracker import Tracker  # noqa: E402

    tracker_wrapper = Tracker(args.tracker_name, args.param_name, "video")
    params = tracker_wrapper.get_parameters()
    params.debug = 0
    if not Path(params.checkpoint).is_file():
        fallback_ckpt = PROJECT_ROOT / "weights/pretrained/TrackingMamba_ep0297.pth.tar"
        if fallback_ckpt.is_file():
            params.checkpoint = str(fallback_ckpt)

    tracker = tracker_wrapper.create_tracker(params)
    num_params = sum(p.numel() for p in tracker.network.parameters())

    # Wrap network.forward in-memory to record exact CUDA-event GPU time and raw/windowed scores
    orig_forward = tracker.network.forward
    gpu_metrics: dict[str, float] = {"gpu_ms": 0.0, "score": 0.0, "response_score": 0.0}
    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)

    def _timed_forward(*f_args, **f_kwargs):
        ev_start.record()
        out_dict = orig_forward(*f_args, **f_kwargs)
        ev_end.record()
        ev_end.synchronize()
        gpu_metrics["gpu_ms"] = float(ev_start.elapsed_time(ev_end))
        score_map = out_dict["score_map"]
        gpu_metrics["score"] = float(score_map.max().item())
        gpu_metrics["response_score"] = float((tracker.output_window * score_map).max().item())
        return out_dict

    tracker.network.forward = _timed_forward

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    init_bbox = [float(v) for v in args.bbox]
    ref_frames: list[dict[str, Any]] = []
    frame_records: list[dict[str, float]] = []

    try:
        ok, frame0 = cap.read()
        if not ok or frame0 is None:
            raise RuntimeError(f"Failed to read initial frame 0 from {video_path}")

        tracker.initialize(frame0, {"init_bbox": init_bbox})
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        for frame_idx in range(1, args.max_frames + 1):
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            out = tracker.track(frame)
            total_ms = (time.perf_counter() - t0) * 1000.0

            bbox = [float(v) for v in out["target_bbox"]]
            score = gpu_metrics["score"]
            resp_score = gpu_metrics["response_score"]
            gpu_ms = gpu_metrics["gpu_ms"]

            if frame_idx <= args.ref_frames:
                ref_frames.append(
                    {
                        "frame_idx": frame_idx,
                        "bbox": bbox,
                        "score": score,
                        "response_score": resp_score,
                    }
                )

            frame_records.append(
                {
                    "total_ms": total_ms,
                    "gpu_ms": gpu_ms,
                    "score": score,
                }
            )
    finally:
        cap.release()

    if not frame_records:
        raise RuntimeError("No frames were tracked from video.")

    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    if len(frame_records) > args.warmup:
        measured = frame_records[args.warmup:]
        warmup_skipped = args.warmup
    else:
        measured = frame_records
        warmup_skipped = 0

    totals = [r["total_ms"] for r in measured]
    gpus = [r["gpu_ms"] for r in measured]
    scores = [r["score"] for r in measured]
    avg_total_ms = float(sum(totals) / len(totals))
    avg_gpu_ms = float(sum(gpus) / len(gpus))

    gpu_full = torch.cuda.get_device_name(0)
    bench_payload = {
        "source": "upstream",
        "model_name": "TrackingMamba (Vim-Small)",
        "params_m": round(num_params / 1e6, 4),
        "checkpoint": Path(params.checkpoint).name,
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda or "N/A",
            "mamba_ssm": getattr(mamba_ssm, "__version__", "unknown"),
            "gpu_name": gpu_full,
            "short_gpu_name": _shorten_gpu(gpu_full),
        },
        "gpu_name": gpu_full,
        "short_gpu_name": _shorten_gpu(gpu_full),
        "precision": "FP32",
        "video": video_path.name,
        "video_path": str(video_path),
        "init_bbox": init_bbox,
        "measured_frames": len(measured),
        "warmup_skipped": warmup_skipped,
        "e2e_fps": round(1000.0 / avg_total_ms if avg_total_ms > 0 else 0.0, 4),
        "pure_infer_fps": round(1000.0 / avg_gpu_ms if avg_gpu_ms > 0 else 0.0, 4),
        "avg_total_ms": round(avg_total_ms, 4),
        "avg_gpu_ms": round(avg_gpu_ms, 4),
        "p95_latency_ms": round(float(np.percentile(totals, 95)), 4),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "avg_score": round(float(sum(scores) / len(scores)), 4),
        "min_score": round(float(min(scores)), 4),
    }

    ref_payload = {
        "source": "upstream",
        "video_path": str(video_path),
        "init_bbox": init_bbox,
        "frames": ref_frames,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path = out_dir / "upstream_ref.json"
    bench_path = out_dir / "upstream_bench.json"
    ref_path.write_text(json.dumps(ref_payload, indent=2), encoding="utf-8")
    bench_path.write_text(json.dumps(bench_payload, indent=2), encoding="utf-8")

    print("==================== UPSTREAM TRACKINGMAMBA BENCHMARK ====================")
    print(f"Env        : Py {bench_payload['env']['python']} | Torch {bench_payload['env']['torch']} | mamba_ssm {bench_payload['env']['mamba_ssm']}")
    print(f"GPU        : {gpu_full} | Params: {bench_payload['params_m']:.2f}M | Peak VRAM: {peak_vram_mb:.0f} MB")
    print(f"Frames     : {len(measured)} (warmup: {warmup_skipped}) | Ref saved: {len(ref_frames)} frames")
    print(
        f"Speed      : E2E={bench_payload['e2e_fps']:.1f} FPS ({avg_total_ms:.1f} ms) | "
        f"Infer={bench_payload['pure_infer_fps']:.1f} FPS (GPU: {avg_gpu_ms:.1f} ms) | "
        f"P95={bench_payload['p95_latency_ms']:.1f} ms"
    )
    print(f"Ref JSON   : {ref_path}")
    print(f"Bench JSON : {bench_path}")
    print("=============================================================")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
