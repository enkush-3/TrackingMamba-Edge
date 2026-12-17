"""Public, frame-oriented tracker API."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from .result import StageTimings, TrackResult

if TYPE_CHECKING:
    import numpy as np

__all__ = ["Tracker", "TrackResult", "StageTimings"]


class Tracker:
    """Track one target on RGB uint8 frames. Boxes use (x, y, width, height) in pixels."""

    def __init__(
        self,
        model: str = "small",
        checkpoint: str | Path | None = None,
        *,
        device: str | None = None,
        precision: str | None = None,
        overrides: Sequence[str] = (),
    ) -> None:
        from trackingmamba.config import load_config

        if model not in ("tiny", "small"):
            raise ValueError("model must be 'tiny' or 'small'")
        self.config = load_config(
            f"configs/vim_{model}.toml",
            checkpoint_override=Path(checkpoint).expanduser().resolve() if checkpoint is not None else None,
            device_override=device,
            precision_override=precision,
            set_overrides=overrides,
        )
        if not self.config.model.checkpoint.is_file():
            raise FileNotFoundError(
                f"Missing {model} weights at {self.config.model.checkpoint}. "
                "Supply the matching tracker file with checkpoint=..."
            )
        try:
            from .engine import TrackingEngine
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                f"Tracking requires {exc.name}. Install the tracking extra with "
                "./install.sh tracking or pip install '.[tracking]'."
            ) from exc
        self.engine = TrackingEngine(self.config)

    def initialize(self, frame: np.ndarray, bbox: Sequence[float]) -> None:
        """Set the reference frame and target. Call again to choose another target."""
        self.engine.initialize(frame, bbox)

    def track(self, frame: np.ndarray, *, measure_timing: bool = False) -> TrackResult:
        """Return the box, confidence and tracking state for the next RGB frame."""
        return self.engine.track(frame, measure_timing=measure_timing)
