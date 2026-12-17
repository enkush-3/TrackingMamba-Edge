"""Choose the crop scale while the tracker is coasting."""

from collections.abc import Sequence


def search_scale(occluded_frames: int, base: float, steps: Sequence[float]) -> float:
    """Expand the search at frames 6 and 16 of a continuous occlusion."""
    if occluded_frames <= 0:
        return base
    if len(steps) < 3:
        raise ValueError("Progressive search requires three scales")
    if occluded_frames <= 5:
        return steps[0]
    if occluded_frames <= 15:
        return steps[1]
    return steps[2]
