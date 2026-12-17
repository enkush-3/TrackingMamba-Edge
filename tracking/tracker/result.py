"""Public frame results. Timings are in milliseconds and boxes are xywh pixels."""
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class StageTimings:
    """Per-frame stage latencies in milliseconds."""

    pre_ms: float
    gpu_ms: float
    post_ms: float


@dataclass
class TrackResult:
    """Single-frame tracking output with state machine and sensor telemetry."""

    bbox: list[float]
    score: float
    state: str = "TRACK"
    skipped: bool = False
    dt_z: float = 0.0
    search_scale: float = 4.0
    timings_ms: Optional[StageTimings] = None
    raw_outputs: dict[str, Any] = field(default_factory=dict)
