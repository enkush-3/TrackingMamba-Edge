"""Rolling telemetry, terminal benchmark summary, and JSON/CSV export utilities."""

from collections import deque
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class FrameRecord:
    """Timing, score, and state record for a single tracked frame."""

    total_ms: float
    pre_ms: float
    gpu_ms: float
    post_ms: float
    io_ms: float
    score: float
    skipped: bool = False
    dt_z: float = 0.0
    state: str = "TRACK"
    search_scale: float = 4.0


@dataclass(frozen=True)
class BenchmarkSummary:
    """Aggregated end-of-run benchmark report values."""

    model_name: str
    params_m: float
    precision: str
    gpu_name: str
    cuda_graph: bool
    measured_frames: int
    warmup_skipped: int
    e2e_fps: float
    pure_infer_fps: float
    avg_total_ms: float
    avg_pre_ms: float
    avg_gpu_ms: float
    avg_post_ms: float
    avg_io_ms: float
    p95_latency_ms: float
    peak_vram_mb: float
    avg_score: float
    min_score: float
    skip_pct: float
    avg_dt_z: float

    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary representation."""
        return asdict(self)

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    def save_csv(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.to_dict()
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(data.keys()))
            writer.writeheader()
            writer.writerow(data)

    def format_report(self) -> str:
        """Render the formatted terminal benchmark summary."""
        cg_tag = " | CUDA Graph: ON" if self.cuda_graph else ""
        lines = [
            "==================== TRACKING BENCHMARK SUMMARY ====================",
            f"Model      : {self.model_name} ({self.params_m:.2f}M) | Precision: {self.precision} | GPU: {self.gpu_name}{cg_tag}",
            f"Frames     : {self.measured_frames} (Warmup skipped: {self.warmup_skipped})",
            f"FPS        : End-to-End = {self.e2e_fps:.1f} FPS | Pure Infer = {self.pure_infer_fps:.1f} FPS",
            (
                f"Latency    : Total = {self.avg_total_ms:.1f} ms "
                f"(Pre: {self.avg_pre_ms:.1f} | GPU: {self.avg_gpu_ms:.1f} | "
                f"Post: {self.avg_post_ms:.1f} | IO: {self.avg_io_ms:.1f})"
            ),
            f"P95 Latency: {self.p95_latency_ms:.1f} ms | Peak VRAM: {self.peak_vram_mb:.0f} MB",
            (
                f"Tracking   : Avg Score = {self.avg_score:.2f} | Min Score = {self.min_score:.2f} | "
                f"Skip = {self.skip_pct:.1f}% | Avg dt_z = {self.avg_dt_z:.2f}"
            ),
            "====================================================================",
        ]
        return "\n".join(lines)


class BenchmarkMeter:
    """Collects per-frame latencies/scores for live HUD display and final summary."""

    def __init__(
        self,
        model_name: str,
        num_params: int,
        precision: str,
        gpu_name: str,
        warmup_frames: int = 20,
        hud_window: int = 20,
        cuda_graph: bool = False,
    ) -> None:
        self.model_name = model_name
        self.params_m = num_params / 1e6
        self.precision = precision
        self.gpu_name = gpu_name
        self.cuda_graph = cuda_graph
        self.warmup_frames = max(0, warmup_frames)
        self._records: list[FrameRecord] = []
        self._window: deque[FrameRecord] = deque(maxlen=max(1, hud_window))

    def record(self, rec: FrameRecord) -> None:
        """Append a single frame record."""
        self._records.append(rec)
        self._window.append(rec)

    @property
    def total_frames(self) -> int:
        return len(self._records)

    @property
    def live_e2e_fps(self) -> float:
        if not self._window:
            return 0.0
        avg_ms = sum(r.total_ms for r in self._window) / len(self._window)
        return 1000.0 / avg_ms if avg_ms > 0.0 else 0.0

    @property
    def live_infer_ms(self) -> float:
        neural = [r for r in self._window if not r.skipped and r.gpu_ms > 0.0]
        if not neural:
            return 0.0
        return sum(r.gpu_ms for r in neural) / len(neural)

    @property
    def live_infer_fps(self) -> float:
        avg_gpu = self.live_infer_ms
        return 1000.0 / avg_gpu if avg_gpu > 0.0 else 0.0

    @property
    def live_skip_pct(self) -> float:
        if not self._window:
            return 0.0
        skipped = sum(1 for r in self._window if r.skipped)
        return 100.0 * skipped / len(self._window)

    def summarize(self, peak_vram_mb: float) -> BenchmarkSummary:
        """Compute aggregate benchmark metrics, skipping warmup frames when available."""
        if not self._records:
            raise ValueError("Cannot summarize BenchmarkMeter with 0 recorded frames.")

        if len(self._records) > self.warmup_frames:
            measured = self._records[self.warmup_frames:]
            warmup_skipped = self.warmup_frames
        else:
            measured = self._records
            warmup_skipped = 0

        n = len(measured)
        totals = [r.total_ms for r in measured]
        avg_total = sum(totals) / n
        avg_pre = sum(r.pre_ms for r in measured) / n
        avg_post = sum(r.post_ms for r in measured) / n
        avg_io = sum(r.io_ms for r in measured) / n

        neural = [r for r in measured if not r.skipped]
        avg_gpu_neural = (sum(r.gpu_ms for r in neural) / len(neural)) if neural else 0.0

        scores = [r.score for r in measured]
        dt_zs = [r.dt_z for r in measured]
        skip_pct = 100.0 * sum(1 for r in measured if r.skipped) / n

        return BenchmarkSummary(
            model_name=self.model_name,
            params_m=self.params_m,
            precision=self.precision,
            gpu_name=self.gpu_name,
            cuda_graph=self.cuda_graph,
            measured_frames=n,
            warmup_skipped=warmup_skipped,
            e2e_fps=1000.0 / avg_total if avg_total > 0.0 else 0.0,
            pure_infer_fps=1000.0 / avg_gpu_neural if avg_gpu_neural > 0.0 else 0.0,
            avg_total_ms=avg_total,
            avg_pre_ms=avg_pre,
            avg_gpu_ms=avg_gpu_neural,
            avg_post_ms=avg_post,
            avg_io_ms=avg_io,
            p95_latency_ms=float(np.percentile(totals, 95)),
            peak_vram_mb=peak_vram_mb,
            avg_score=sum(scores) / n,
            min_score=min(scores),
            skip_pct=skip_pct,
            avg_dt_z=sum(dt_zs) / n,
        )
