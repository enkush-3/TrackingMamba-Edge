"""Decide when a Kalman prediction can replace an inference step."""

from trackingmamba.config import AdaptiveSkipConfig


def is_stable(config: AdaptiveSkipConfig, score: float, dt_z: float,
              dt_threshold: float, innovation: float) -> bool:
    return (score >= config.skip_score_thresh
            and dt_z < dt_threshold
            and innovation < config.max_innovation_ratio)


def should_skip(config: AdaptiveSkipConfig, *, occluded: bool, stable_frames: int,
                consecutive_skips: int, score: float, dt_z: float,
                dt_threshold: float, innovation: float) -> bool:
    return (config.enabled and not occluded
            and stable_frames >= config.min_stable_frames
            and consecutive_skips < config.max_skip
            and is_stable(config, score, dt_z, dt_threshold, innovation))
