"""Lightweight pure-NumPy 8-state Constant-Velocity Kalman Filter for bounding boxes."""

import math
from typing import Optional, Sequence

import numpy as np


class ConstantVelocityKalman:
    """8-state [cx, cy, w, h, vx, vy, vw, vh] Kalman filter with damping and size freezing."""

    def __init__(self) -> None:
        self._x = np.zeros(8, dtype=np.float64)
        self._p = np.eye(8, dtype=np.float64)
        self._f = np.eye(8, dtype=np.float64)
        for i in range(4):
            self._f[i, i + 4] = 1.0
        self._h = np.zeros((4, 8), dtype=np.float64)
        for i in range(4):
            self._h[i, i] = 1.0
        self._i8 = np.eye(8, dtype=np.float64)
        self._initialized = False

        self._std_pos = 1.0 / 20.0
        self._std_vel = 1.0 / 160.0

    @staticmethod
    def _xywh_to_cxcywh(bbox: Sequence[float]) -> np.ndarray:
        x, y, w, h = (float(v) for v in bbox)
        return np.array([x + 0.5 * w, y + 0.5 * h, max(w, 4.0), max(h, 4.0)], dtype=np.float64)

    @staticmethod
    def _cxcywh_to_xywh(state: np.ndarray) -> list[float]:
        cx, cy, w, h = (float(state[0]), float(state[1]), max(float(state[2]), 4.0), max(float(state[3]), 4.0))
        return [cx - 0.5 * w, cy - 0.5 * h, w, h]

    @property
    def bbox(self) -> list[float]:
        """Current filtered bounding box as [x, y, w, h]."""
        return self._cxcywh_to_xywh(self._x)

    @property
    def velocity(self) -> list[float]:
        """Current velocity components [vx, vy, vw, vh]."""
        return [float(v) for v in self._x[4:8]]

    def init(self, bbox: Sequence[float]) -> None:
        """Initialize or re-anchor state and covariance from [x, y, w, h]."""
        z = self._xywh_to_cxcywh(bbox)
        self._x[:4] = z
        self._x[4:] = 0.0
        scale = max(float(z[2]), float(z[3]), 16.0)
        std = np.array(
            [
                2.0 * self._std_pos * scale,
                2.0 * self._std_pos * scale,
                2.0 * self._std_pos * scale,
                2.0 * self._std_pos * scale,
                10.0 * self._std_vel * scale,
                10.0 * self._std_vel * scale,
                10.0 * self._std_vel * scale,
                10.0 * self._std_vel * scale,
            ],
            dtype=np.float64,
        )
        self._p = np.diag(np.square(std))
        self._initialized = True

    def reset_velocity(self, bbox: Optional[Sequence[float]] = None) -> list[float]:
        """Zero velocities and reset velocity covariance, optionally re-anchoring position/size."""
        if not self._initialized:
            if bbox is None:
                raise RuntimeError("ConstantVelocityKalman.init() must be called before reset_velocity().")
            self.init(bbox)
            return self.bbox

        if bbox is not None:
            z = self._xywh_to_cxcywh(bbox)
            self._x[:4] = z

        self._x[4:8] = 0.0
        scale = max(float(self._x[2]), float(self._x[3]), 16.0)
        if bbox is not None:
            pos_var = (2.0 * self._std_pos * scale) ** 2
            self._p[:4, :4] = np.diag([pos_var] * 4)
        vel_var = (10.0 * self._std_vel * scale) ** 2
        self._p[:4, 4:] = 0.0
        self._p[4:, :4] = 0.0
        self._p[4:, 4:] = np.diag([vel_var] * 4)
        return self.bbox

    def reanchor(self, bbox: Sequence[float]) -> list[float]:
        """Re-anchor position/size to bbox and cleanly zero stale velocity impulse."""
        return self.reset_velocity(bbox)

    def predict(self, damping: float = 1.0, freeze_size: bool = False) -> list[float]:
        """Advance state by one frame with optional velocity damping and frozen size."""
        if not self._initialized:
            raise RuntimeError("ConstantVelocityKalman.init() must be called before predict().")

        if damping < 1.0:
            self._x[4:6] *= damping
        if freeze_size:
            self._x[6:8] = 0.0
        elif damping < 1.0:
            self._x[6:8] *= damping

        scale = max(float(self._x[2]), float(self._x[3]), 16.0)
        q_std = np.array(
            [
                self._std_pos * scale,
                self._std_pos * scale,
                0.5 * self._std_pos * scale,
                0.5 * self._std_pos * scale,
                self._std_vel * scale,
                self._std_vel * scale,
                0.5 * self._std_vel * scale,
                0.5 * self._std_vel * scale,
            ],
            dtype=np.float64,
        )
        q_mat = np.diag(np.square(q_std))

        self._x = self._f @ self._x
        self._x[2] = max(self._x[2], 4.0)
        self._x[3] = max(self._x[3], 4.0)
        self._p = self._f @ self._p @ self._f.T + q_mat
        return self._cxcywh_to_xywh(self._x)

    def innovation_norm(self, bbox: Sequence[float]) -> float:
        """Compute scale-normalized residual between predicted state and measured bbox."""
        if not self._initialized:
            return 0.0
        z = self._xywh_to_cxcywh(bbox)
        diag = math.hypot(max(float(self._x[2]), 1.0), max(float(self._x[3]), 1.0))
        center_err = math.hypot(float(z[0] - self._x[0]), float(z[1] - self._x[1]))
        size_err = math.hypot(float(z[2] - self._x[2]), float(z[3] - self._x[3]))
        return (center_err + 0.5 * size_err) / diag

    def update(self, bbox: Sequence[float], freeze_size: bool = False) -> list[float]:
        """Assimilate a measured [x, y, w, h] observation using Joseph-form covariance update."""
        if not self._initialized:
            self.init(bbox)
            return self.bbox

        z = self._xywh_to_cxcywh(bbox)
        if freeze_size:
            z[2] = self._x[2]
            z[3] = self._x[3]

        scale = max(float(self._x[2]), float(self._x[3]), 16.0)
        r_std = np.array(
            [
                self._std_pos * scale,
                self._std_pos * scale,
                self._std_pos * scale,
                self._std_pos * scale,
            ],
            dtype=np.float64,
        )
        r_mat = np.diag(np.square(r_std))

        y = z - self._h @ self._x
        s_mat = self._h @ self._p @ self._h.T + r_mat
        k_gain = np.linalg.solve(s_mat, self._h @ self._p).T

        self._x = self._x + k_gain @ y
        self._x[2] = max(self._x[2], 4.0)
        self._x[3] = max(self._x[3], 4.0)
        if freeze_size:
            self._x[2] = z[2]
            self._x[3] = z[3]
            self._x[6:8] = 0.0

        ikh = self._i8 - k_gain @ self._h
        self._p = ikh @ self._p @ ikh.T + k_gain @ r_mat @ k_gain.T
        return self._cxcywh_to_xywh(self._x)
