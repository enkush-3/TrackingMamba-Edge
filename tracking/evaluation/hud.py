"""Live OpenCV HUD overlay matching the TrackingMamba telemetry panel."""

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from trackingmamba.utils.labels import state_label

# BGR colors per tracking state
_STATE_COLORS: dict[str, tuple[int, int, int]] = {
    "TRACK": (118, 230, 0),       # Green
    "SKIP-KF": (255, 210, 60),    # Cyan / Blue
    "OCCLUDED": (0, 165, 255),    # Orange
    "RE-DETECT": (60, 80, 255),   # Red-Orange
}


@dataclass(frozen=True)
class HUDMetrics:
    """Telemetry metrics displayed in the live video HUD."""

    model_name: str
    precision: str
    e2e_fps: float
    infer_fps: float
    infer_ms: float
    score: float
    state: str
    vram_mb: float
    skip_pct: float
    search_scale: float
    cuda_graph: bool = False
    dt_z: float = 0.0


class TrackingHUD:
    """Semi-transparent OpenCV telemetry overlay with toggleable visibility."""

    def __init__(self, visible: bool = True) -> None:
        self.visible = visible
        self._font = cv2.FONT_HERSHEY_SIMPLEX
        self._font_scale = 0.50
        self._thickness = 1

    def toggle(self) -> bool:
        """Toggle HUD visibility and return the updated state."""
        self.visible = not self.visible
        return self.visible

    @staticmethod
    def color_for_state(state: str) -> tuple[int, int, int]:
        """Return BGR color for a tracking state."""
        return _STATE_COLORS.get(state, (118, 230, 0))

    def draw_bbox(
        self,
        frame: np.ndarray,
        bbox: Sequence[float],
        state: str = "TRACK",
    ) -> np.ndarray:
        """Draw the state-colored tracked bounding box on the frame."""
        x, y, w, h = (int(round(v)) for v in bbox)
        color = self.color_for_state(state)
        thickness = 2 if state in ("TRACK", "SKIP-KF") else 3
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
        return frame

    def draw(self, frame: np.ndarray, metrics: HUDMetrics) -> np.ndarray:
        """Render the semi-transparent top-left telemetry HUD onto the frame."""
        if not self.visible:
            return frame

        exec_tag = "CG" if metrics.cuda_graph else "Eager"
        state_color = self.color_for_state(metrics.state)
        lines = [
            f"TrackingMamba | {metrics.model_name} | {metrics.precision} | {exec_tag}",
            f"FPS: {metrics.e2e_fps:.1f} (Infer: {metrics.infer_fps:.1f}) | {metrics.infer_ms:.1f} ms",
            f"Score: {metrics.score:.2f} | dt_z: {metrics.dt_z:.2f} | State: {state_label(metrics.state)}",
            f"VRAM: {metrics.vram_mb:.0f} MB | Skip: {metrics.skip_pct:.0f}% | Scale: {metrics.search_scale:g}x",
            "[r] Reset   [h] Hide HUD   [q] Quit",
        ]
        line_colors = [
            (245, 248, 255),
            (225, 235, 245),
            state_color,
            (225, 235, 245),
            (175, 188, 202),
        ]

        img_h, img_w = frame.shape[:2]
        if img_h < 24 or img_w < 24:
            return frame

        sizes = [cv2.getTextSize(text, self._font, self._font_scale, self._thickness) for text in lines]
        max_text_w = max(sz[0][0] for sz in sizes)
        line_h = max(sz[0][1] + sz[1] for sz in sizes) + 6

        margin = 12
        pad_x = 12
        pad_y = 10
        x1 = min(margin, img_w - 1)
        y1 = min(margin, img_h - 1)
        x2 = min(x1 + max_text_w + 2 * pad_x, img_w)
        y2 = min(y1 + len(lines) * line_h + 2 * pad_y - 4, img_h)
        if x2 <= x1 or y2 <= y1:
            return frame

        roi = frame[y1:y2, x1:x2]
        bg = np.full_like(roi, (28, 22, 18))
        cv2.addWeighted(bg, 0.68, roi, 0.32, 0.0, dst=roi)
        cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), (135, 115, 95), 1)
        cv2.line(frame, (x1 + 1, y1 + 1), (x2 - 2, y1 + 1), state_color, 2)

        baseline_y = y1 + pad_y + sizes[0][0][1]
        for idx, (text, color) in enumerate(zip(lines, line_colors)):
            y_pos = baseline_y + idx * line_h
            if y_pos >= y2 - 2:
                break
            cv2.putText(
                frame,
                text,
                (x1 + pad_x, y_pos),
                self._font,
                self._font_scale,
                color,
                self._thickness,
                cv2.LINE_AA,
            )

        return frame
