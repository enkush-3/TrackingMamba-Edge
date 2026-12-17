"""Multi-frame confirmation of a detection following target loss."""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass
class Recovery:
    """Count consecutive high-confidence boxes of a plausible size."""

    threshold: float
    required_frames: int
    streak: int = 0

    def reset(self) -> None:
        self.streak = 0

    def observe(self, bbox: Sequence[float], score: float, frozen_wh: tuple[float, float]) -> bool:
        fw, fh = frozen_wh
        w, h = float(bbox[2]), float(bbox[3])
        plausible = (0.4 * fw <= w <= 2.5 * fw) and (0.4 * fh <= h <= 2.5 * fh)
        self.streak = self.streak + 1 if score >= self.threshold and plausible else 0
        return self.streak >= self.required_frames
