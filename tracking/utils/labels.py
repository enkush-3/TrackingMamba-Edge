"""Readable tracking labels shared by the live display, logs and reports."""

from typing import Mapping


KALMAN_SKIP_LABEL = "Frame skipped (Kalman filter prediction)"


def state_label(state: str) -> str:
    """Keep the tracker state code stable for existing applications and recordings."""
    return KALMAN_SKIP_LABEL if state == "SKIP-KF" else state


def format_state_counts(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{state_label(state)}={count}" for state, count in counts.items())
