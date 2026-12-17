"""Online calibration of Mamba time-step statistics."""

import math


class DeltaTMonitor:
    """Online EMA mean/variance tracker for final-layer Mamba delta_t selectivity."""

    def __init__(self, ema_alpha: float = 0.05, warmup_frames: int = 10) -> None:
        self.ema_alpha = ema_alpha
        self.warmup_frames = max(1, warmup_frames)
        self.count: int = 0
        self.ema_mean: float = 0.0
        self.ema_var: float = 0.0

    def reset(self) -> None:
        self.count = 0
        self.ema_mean = 0.0
        self.ema_var = 0.0

    def compute_z(self, dt_mean: float) -> float:
        """Compute standardized deviation |dt_mean - ema_mean| / (ema_std + 1e-5)."""
        if self.count < self.warmup_frames:
            return 0.0
        ema_std = math.sqrt(max(self.ema_var, 0.0))
        return abs(dt_mean - self.ema_mean) / (ema_std + 1e-5)

    def update(self, dt_mean: float) -> None:
        """Update EMA mean and variance (call only on confident TRACK frames)."""
        if self.count == 0:
            self.ema_mean = dt_mean
            self.ema_var = 0.0
            self.count = 1
            return

        diff = dt_mean - self.ema_mean
        self.ema_mean += self.ema_alpha * diff
        self.ema_var = (1.0 - self.ema_alpha) * (self.ema_var + self.ema_alpha * diff * diff)
        self.count += 1
