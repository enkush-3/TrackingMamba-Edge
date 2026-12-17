"""Detect occlusion, manage adaptive frame skipping and expand the search region during recovery."""

from dataclasses import dataclass
from typing import Optional, Sequence

from trackingmamba.config.loader import AdaptiveSkipConfig, MambaSensorConfig, OcclusionGuardConfig
from trackingmamba.exp.motion import ConstantVelocityKalman, is_stable, should_skip
from trackingmamba.processing.box_ops import clip_box
from .delta_t_sensor import DeltaTMonitor
from .progressive_search import search_scale as progressive_scale
from .recovery import Recovery

_EMA_UPDATE_SCORE_THRESH = 0.70


@dataclass(frozen=True)
class PreStepDecision:
    """Pre-inference routing decision from Kalman & OcclusionGuard."""

    should_skip: bool
    state: str
    predicted_bbox: list[float]
    crop_state: list[float]
    search_scale: float


@dataclass(frozen=True)
class PostStepResult:
    """Post-inference gated state update."""

    bbox: list[float]
    state: str
    dt_z: float
    search_scale: float


class OcclusionGuard:
    """State machine managing TRACK, SKIP-KF, OCCLUDED, and RE-DETECT transitions."""

    def __init__(
        self,
        sensor_cfg: MambaSensorConfig = MambaSensorConfig(False, 0.05, 10, 2.5),
        skip_cfg: AdaptiveSkipConfig = AdaptiveSkipConfig(False, 1, 5, 0.72, 0.15),
        guard_cfg: OcclusionGuardConfig = OcclusionGuardConfig(True, 0.45, 0.60),
        base_search_factor: float = 4.0,
        clip_margin: int = 10,
    ) -> None:
        self.sensor_cfg = sensor_cfg
        self.skip_cfg = skip_cfg
        self.guard_cfg = guard_cfg
        self.base_search_factor = base_search_factor
        self.clip_margin = clip_margin

        self.kf = ConstantVelocityKalman()
        self.dt_monitor = DeltaTMonitor(
            ema_alpha=sensor_cfg.ema_alpha,
            warmup_frames=sensor_cfg.warmup_frames,
        )

        self.occ_frames: int = 0
        self.recovery = Recovery(guard_cfg.recover_score_thresh, guard_cfg.recover_confirm_frames)
        self.stable_track_frames: int = 0
        self.consecutive_skips: int = 0
        self.last_score: float = 1.0
        self.last_dt_z: float = 0.0
        self.last_innovation: float = 0.0
        self._frozen_wh: tuple[float, float] = (32.0, 32.0)
        self._coasted_bbox: list[float] = [0.0, 0.0, 32.0, 32.0]

    def reset(self, init_bbox: Sequence[float]) -> None:
        """Reset all state machine counters, Kalman filter, and delta_t calibration."""
        box = [float(v) for v in init_bbox]
        self.kf.init(box)
        self.dt_monitor.reset()
        self.occ_frames = 0
        self.recovery.reset()
        self.stable_track_frames = 0
        self.consecutive_skips = 0
        self.last_score = 1.0
        self.last_dt_z = 0.0
        self.last_innovation = 0.0
        self._frozen_wh = (max(box[2], 4.0), max(box[3], 4.0))
        self._coasted_bbox = list(box)

    def _search_scale_for_occ(self, occ_frames: int) -> float:
        frames = occ_frames if self.guard_cfg.enabled else 0
        return progressive_scale(frames, self.base_search_factor, self.guard_cfg.search_scale_steps)

    def _apply_frozen_size(self, bbox: Sequence[float], image_shape: tuple[int, int]) -> list[float]:
        cx = bbox[0] + 0.5 * bbox[2]
        cy = bbox[1] + 0.5 * bbox[3]
        fw, fh = self._frozen_wh
        return clip_box([cx - 0.5 * fw, cy - 0.5 * fh, fw, fh], image_shape[0], image_shape[1], self.clip_margin)

    def step_pre_inference(
        self,
        current_state: Sequence[float],
        image_shape: tuple[int, int],
    ) -> PreStepDecision:
        """Advance Kalman filter and decide whether to skip Mamba or expand search scale."""
        in_occ = self.guard_cfg.enabled and self.occ_frames > 0
        if in_occ:
            damping = self.guard_cfg.velocity_damping if self.occ_frames <= self.guard_cfg.max_coast_frames else 0.0
            raw_pred = self.kf.predict(damping=damping, freeze_size=True)
            pred_bbox = self._apply_frozen_size(raw_pred, image_shape)
        else:
            raw_pred = self.kf.predict(damping=1.0, freeze_size=False)
            pred_bbox = clip_box(raw_pred, image_shape[0], image_shape[1], self.clip_margin)

        self._coasted_bbox = pred_bbox

        can_skip = should_skip(
            self.skip_cfg,
            occluded=in_occ,
            stable_frames=self.stable_track_frames,
            consecutive_skips=self.consecutive_skips,
            score=self.last_score,
            dt_z=self.last_dt_z,
            dt_threshold=self.sensor_cfg.dt_anomaly_thresh,
            innovation=self.last_innovation,
        )
        if can_skip:
            self.consecutive_skips += 1
            return PreStepDecision(
                should_skip=True,
                state="SKIP-KF",
                predicted_bbox=pred_bbox,
                crop_state=pred_bbox,
                search_scale=self.base_search_factor,
            )

        self.consecutive_skips = 0
        search_scale = self._search_scale_for_occ(self.occ_frames)
        crop_state = pred_bbox if in_occ else [float(v) for v in current_state]
        pre_state = "RE-DETECT" if (in_occ and search_scale > self.guard_cfg.search_scale_steps[0]) else (
            "OCCLUDED" if in_occ else "TRACK"
        )
        return PreStepDecision(
            should_skip=False,
            state=pre_state,
            predicted_bbox=pred_bbox,
            crop_state=crop_state,
            search_scale=search_scale,
        )

    def step_post_inference(
        self,
        pred_bbox: list[float],
        score: float,
        dt_mean: Optional[float],
        image_shape: tuple[int, int],
    ) -> PostStepResult:
        """Evaluate occlusion/recovery gating, update Kalman & delta_t EMA, and set skip eligibility."""
        dt_z = self.dt_monitor.compute_z(dt_mean) if (self.sensor_cfg.enabled and dt_mean is not None) else 0.0
        innovation = self.kf.innovation_norm(pred_bbox)

        self.last_score = score
        self.last_dt_z = dt_z
        self.last_innovation = innovation

        if not self.guard_cfg.enabled:
            self.kf.update(pred_bbox, freeze_size=False)
            if self.sensor_cfg.enabled and dt_mean is not None and score >= _EMA_UPDATE_SCORE_THRESH:
                self.dt_monitor.update(dt_mean)
            if is_stable(self.skip_cfg, score, dt_z, self.sensor_cfg.dt_anomaly_thresh, innovation):
                self.stable_track_frames += 1
            else:
                self.stable_track_frames = 0
            return PostStepResult(
                bbox=pred_bbox,
                state="TRACK",
                dt_z=dt_z,
                search_scale=self.base_search_factor,
            )

        # Active OcclusionGuard state transitions
        if self.occ_frames > 0:
            if self.recovery.observe(pred_bbox, score, self._frozen_wh):
                if self.guard_cfg.reset_velocity_on_recover:
                    self.kf.reanchor(pred_bbox)
                else:
                    self.kf.update(pred_bbox, freeze_size=False)
                self.occ_frames = 0
                self.recovery.reset()
                self.stable_track_frames = 0
                self._frozen_wh = (max(pred_bbox[2], 4.0), max(pred_bbox[3], 4.0))
                if self.sensor_cfg.enabled and dt_mean is not None and score >= _EMA_UPDATE_SCORE_THRESH:
                    self.dt_monitor.update(dt_mean)
                return PostStepResult(
                    bbox=pred_bbox,
                    state="TRACK",
                    dt_z=dt_z,
                    search_scale=self.base_search_factor,
                )

            # Tentative recovery frame: keep current OCCLUDED/RE-DETECT state, scale, and KF velocity untouched
            if self.recovery.streak:
                self.stable_track_frames = 0
                curr_scale = self._search_scale_for_occ(self.occ_frames)
                state_label = "RE-DETECT" if curr_scale > self.guard_cfg.search_scale_steps[0] else "OCCLUDED"
                coasted = self._apply_frozen_size(self._coasted_bbox, image_shape)
                return PostStepResult(
                    bbox=coasted,
                    state=state_label,
                    dt_z=dt_z,
                    search_scale=curr_scale,
                )

            self.occ_frames += 1
            self.stable_track_frames = 0
            next_scale = self._search_scale_for_occ(self.occ_frames)
            state_label = "RE-DETECT" if next_scale > self.guard_cfg.search_scale_steps[0] else "OCCLUDED"
            coasted = self._apply_frozen_size(self._coasted_bbox, image_shape)
            return PostStepResult(
                bbox=coasted,
                state=state_label,
                dt_z=dt_z,
                search_scale=next_scale,
            )

        # Currently in TRACK state: check occlusion trigger
        occ_triggered = (score < self.guard_cfg.occ_score_thresh) or (
            score < self.guard_cfg.soft_occ_score_thresh and dt_z > self.sensor_cfg.dt_anomaly_thresh
        )
        if occ_triggered:
            self.occ_frames = 1
            self.recovery.reset()
            self.stable_track_frames = 0
            coasted = self._apply_frozen_size(self._coasted_bbox, image_shape)
            return PostStepResult(
                bbox=coasted,
                state="OCCLUDED",
                dt_z=dt_z,
                search_scale=self._search_scale_for_occ(self.occ_frames),
            )

        # Healthy TRACK frame
        self.kf.update(pred_bbox, freeze_size=False)
        if score >= 0.65:
            self._frozen_wh = (max(pred_bbox[2], 4.0), max(pred_bbox[3], 4.0))
        if self.sensor_cfg.enabled and dt_mean is not None and score >= _EMA_UPDATE_SCORE_THRESH:
            self.dt_monitor.update(dt_mean)

        if is_stable(self.skip_cfg, score, dt_z, self.sensor_cfg.dt_anomaly_thresh, innovation):
            self.stable_track_frames += 1
        else:
            self.stable_track_frames = 0

        return PostStepResult(
            bbox=pred_bbox,
            state="TRACK",
            dt_z=dt_z,
            search_scale=self.base_search_factor,
        )
