"""Standard Single-Object Tracking (SOT) One-Pass Evaluation (OPE) and post-occlusion metrics."""

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np

SUCCESS_THRESHOLDS = np.linspace(0.0, 1.0, 101, dtype=np.float64)
PRECISION_THRESHOLDS = np.linspace(0.0, 50.0, 51, dtype=np.float64)
NORM_PRECISION_THRESHOLDS = np.linspace(0.0, 0.5, 51, dtype=np.float64)


@dataclass
class SequenceEvalResult:
    """Quantitative OPE metrics for a single tracking sequence."""

    sequence_id: str
    total_frames: int
    valid_frames: int
    auc_pct: float
    pr20_pct: float
    npr_auc_pct: float
    npr20_pct: float
    mean_iou_pct: float
    op50_pct: float
    op75_pct: float
    occ_episodes: int
    occ_frames: int
    post_occ_recovered_episodes: int
    post_occ_recovery_rate_pct: Optional[float]
    post_occ_mean_iou_pct: Optional[float]
    avg_fps: float
    pure_infer_fps: float
    avg_gpu_ms: float
    skip_pct: float
    state_counts: dict[str, int]
    success_curve: list[float]
    precision_curve: list[float]
    norm_precision_curve: list[float]

    def to_summary_row(self) -> dict[str, Any]:
        """Return flat CSV-friendly dict without curve arrays."""
        data = asdict(self)
        data.pop("success_curve", None)
        data.pop("precision_curve", None)
        data.pop("norm_precision_curve", None)
        return data


def compute_iou_xywh(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Compute elementwise IoU for [N, 4] [x, y, w, h] bounding boxes."""
    pred_f = np.asarray(pred, dtype=np.float64)
    gt_f = np.asarray(gt, dtype=np.float64)

    px1, py1, pw, ph = pred_f[:, 0], pred_f[:, 1], np.maximum(0.0, pred_f[:, 2]), np.maximum(0.0, pred_f[:, 3])
    gx1, gy1, gw, gh = gt_f[:, 0], gt_f[:, 1], np.maximum(0.0, gt_f[:, 2]), np.maximum(0.0, gt_f[:, 3])
    px2, py2 = px1 + pw, py1 + ph
    gx2, gy2 = gx1 + gw, gy1 + gh

    inter_w = np.maximum(0.0, np.minimum(px2, gx2) - np.maximum(px1, gx1))
    inter_h = np.maximum(0.0, np.minimum(py2, gy2) - np.maximum(py1, gy1))
    inter = inter_w * inter_h
    union = pw * ph + gw * gh - inter
    return np.where(union > 1e-9, inter / np.maximum(union, 1e-9), 0.0)


def compute_center_error(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Compute pixel center location error (CLE) between [N, 4] [x, y, w, h] boxes."""
    pred_f = np.asarray(pred, dtype=np.float64)
    gt_f = np.asarray(gt, dtype=np.float64)
    pcx = pred_f[:, 0] + 0.5 * pred_f[:, 2]
    pcy = pred_f[:, 1] + 0.5 * pred_f[:, 3]
    gcx = gt_f[:, 0] + 0.5 * gt_f[:, 2]
    gcy = gt_f[:, 1] + 0.5 * gt_f[:, 3]
    return np.hypot(pcx - gcx, pcy - gcy)


def compute_norm_center_error(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Compute LaSOT normalized center location error (dx / gt_w, dy / gt_h)."""
    pred_f = np.asarray(pred, dtype=np.float64)
    gt_f = np.asarray(gt, dtype=np.float64)
    pcx = pred_f[:, 0] + 0.5 * pred_f[:, 2]
    pcy = pred_f[:, 1] + 0.5 * pred_f[:, 3]
    gcx = gt_f[:, 0] + 0.5 * gt_f[:, 2]
    gcy = gt_f[:, 1] + 0.5 * gt_f[:, 3]
    gw = np.maximum(gt_f[:, 2], 1e-6)
    gh = np.maximum(gt_f[:, 3], 1e-6)
    return np.hypot((pcx - gcx) / gw, (pcy - gcy) / gh)


def compute_post_occlusion_metrics(
    ious: np.ndarray,
    valid_mask: np.ndarray,
    full_occlusion: Optional[np.ndarray],
    window: int = 30,
    recovery_iou_thresh: float = 0.50,
) -> tuple[int, int, int, Optional[float], Optional[float]]:
    """Measure post-occlusion recovery rate and mean IoU in the `window` frames after each occlusion ends."""
    if full_occlusion is None or len(full_occlusion) == 0:
        return 0, 0, 0, None, None

    occ = np.asarray(full_occlusion, dtype=np.int32) > 0
    n = min(len(ious), len(occ))
    occ = occ[:n]
    occ_frames = int(np.sum(occ))
    if occ_frames == 0:
        return 0, 0, 0, None, None

    episodes: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if not occ[i]:
            i += 1
            continue
        j = i
        while j < n and occ[j]:
            j += 1
        episodes.append((i, j - 1))
        i = j

    recovered_eps = 0
    eval_eps = 0
    post_ious: list[float] = []
    for _start, end in episodes:
        lo = end + 1
        hi = min(n, end + 1 + window)
        if lo >= hi:
            continue
        win_valid = valid_mask[lo:hi]
        win_ious = ious[lo:hi][win_valid]
        if len(win_ious) == 0:
            continue
        eval_eps += 1
        if float(np.max(win_ious)) >= recovery_iou_thresh:
            recovered_eps += 1
        post_ious.extend(float(v) for v in win_ious)

    rec_rate = (100.0 * recovered_eps / eval_eps) if eval_eps > 0 else None
    post_mean_iou = (100.0 * float(np.mean(post_ious))) if post_ious else None
    return len(episodes), occ_frames, recovered_eps, rec_rate, post_mean_iou


def evaluate_sequence(
    sequence_id: str,
    pred_boxes: np.ndarray,
    gt_boxes: np.ndarray,
    full_occlusion: Optional[np.ndarray] = None,
    out_of_view: Optional[np.ndarray] = None,
    avg_fps: float = 0.0,
    pure_infer_fps: float = 0.0,
    avg_gpu_ms: float = 0.0,
    skip_pct: float = 0.0,
    state_counts: Optional[Mapping[str, int]] = None,
) -> SequenceEvalResult:
    """Compute complete OPE metrics for one sequence."""
    pred = np.asarray(pred_boxes, dtype=np.float64)
    gt = np.asarray(gt_boxes, dtype=np.float64)
    n = min(len(pred), len(gt))
    pred = pred[:n]
    gt = gt[:n]

    absent = np.zeros(n, dtype=bool)
    if full_occlusion is not None:
        absent |= np.asarray(full_occlusion[:n], dtype=np.int32) > 0
    if out_of_view is not None:
        absent |= np.asarray(out_of_view[:n], dtype=np.int32) > 0

    valid = (gt[:, 2] > 0.0) & (gt[:, 3] > 0.0) & np.all(np.isfinite(gt), axis=1) & (~absent)
    valid_count = int(np.sum(valid))

    ious = compute_iou_xywh(pred, gt)
    cle = compute_center_error(pred, gt)
    ncle = compute_norm_center_error(pred, gt)

    if valid_count > 0:
        v_ious = ious[valid]
        v_cle = cle[valid]
        v_ncle = ncle[valid]
        success_curve = [float(np.mean(v_ious > t)) if t > 0.0 else float(np.mean(v_ious >= 0.0)) for t in SUCCESS_THRESHOLDS]
        precision_curve = [float(np.mean(v_cle <= t)) for t in PRECISION_THRESHOLDS]
        norm_prec_curve = [float(np.mean(v_ncle <= t)) for t in NORM_PRECISION_THRESHOLDS]

        auc_pct = float(np.mean(success_curve) * 100.0)
        pr20_pct = float(np.mean(v_cle <= 20.0) * 100.0)
        npr_auc_pct = float(np.mean(norm_prec_curve) * 100.0)
        npr20_pct = float(np.mean(v_ncle <= 0.20) * 100.0)
        mean_iou_pct = float(np.mean(v_ious) * 100.0)
        op50_pct = float(np.mean(v_ious >= 0.50) * 100.0)
        op75_pct = float(np.mean(v_ious >= 0.75) * 100.0)
    else:
        success_curve = [0.0] * len(SUCCESS_THRESHOLDS)
        precision_curve = [0.0] * len(PRECISION_THRESHOLDS)
        norm_prec_curve = [0.0] * len(NORM_PRECISION_THRESHOLDS)
        auc_pct = pr20_pct = npr_auc_pct = npr20_pct = mean_iou_pct = op50_pct = op75_pct = 0.0

    occ_eps, occ_frames, rec_eps, rec_rate, post_iou = compute_post_occlusion_metrics(
        ious=ious,
        valid_mask=valid,
        full_occlusion=full_occlusion[:n] if full_occlusion is not None else None,
        window=30,
    )

    return SequenceEvalResult(
        sequence_id=sequence_id,
        total_frames=n,
        valid_frames=valid_count,
        auc_pct=round(auc_pct, 3),
        pr20_pct=round(pr20_pct, 3),
        npr_auc_pct=round(npr_auc_pct, 3),
        npr20_pct=round(npr20_pct, 3),
        mean_iou_pct=round(mean_iou_pct, 3),
        op50_pct=round(op50_pct, 3),
        op75_pct=round(op75_pct, 3),
        occ_episodes=occ_eps,
        occ_frames=occ_frames,
        post_occ_recovered_episodes=rec_eps,
        post_occ_recovery_rate_pct=round(rec_rate, 3) if rec_rate is not None else None,
        post_occ_mean_iou_pct=round(post_iou, 3) if post_iou is not None else None,
        avg_fps=round(avg_fps, 2),
        pure_infer_fps=round(pure_infer_fps, 2),
        avg_gpu_ms=round(avg_gpu_ms, 3),
        skip_pct=round(skip_pct, 2),
        state_counts=dict(state_counts or {}),
        success_curve=[round(v, 5) for v in success_curve],
        precision_curve=[round(v, 5) for v in precision_curve],
        norm_precision_curve=[round(v, 5) for v in norm_prec_curve],
    )


def aggregate_sot_results(seq_results: Sequence[SequenceEvalResult]) -> dict[str, Any]:
    """Aggregate per-sequence OPE results using standard sequence-averaged LaSOT protocol."""
    if not seq_results:
        return {}

    n = len(seq_results)
    mean_success_curve = np.mean([r.success_curve for r in seq_results], axis=0).tolist()
    mean_prec_curve = np.mean([r.precision_curve for r in seq_results], axis=0).tolist()
    mean_norm_prec_curve = np.mean([r.norm_precision_curve for r in seq_results], axis=0).tolist()

    total_occ_eps = sum(r.occ_episodes for r in seq_results)
    total_occ_frames = sum(r.occ_frames for r in seq_results)
    total_rec_eps = sum(r.post_occ_recovered_episodes for r in seq_results)
    post_ious = [r.post_occ_mean_iou_pct for r in seq_results if r.post_occ_mean_iou_pct is not None]
    post_rec_rate = (100.0 * total_rec_eps / total_occ_eps) if total_occ_eps > 0 else None

    state_totals: dict[str, int] = {}
    for r in seq_results:
        for st, cnt in r.state_counts.items():
            state_totals[st] = state_totals.get(st, 0) + int(cnt)

    return {
        "num_sequences": n,
        "total_frames": sum(r.total_frames for r in seq_results),
        "valid_frames": sum(r.valid_frames for r in seq_results),
        "auc_pct": round(float(sum(r.auc_pct for r in seq_results) / n), 3),
        "pr20_pct": round(float(sum(r.pr20_pct for r in seq_results) / n), 3),
        "npr_auc_pct": round(float(sum(r.npr_auc_pct for r in seq_results) / n), 3),
        "npr20_pct": round(float(sum(r.npr20_pct for r in seq_results) / n), 3),
        "mean_iou_pct": round(float(sum(r.mean_iou_pct for r in seq_results) / n), 3),
        "op50_pct": round(float(sum(r.op50_pct for r in seq_results) / n), 3),
        "op75_pct": round(float(sum(r.op75_pct for r in seq_results) / n), 3),
        "occ_episodes": total_occ_eps,
        "occ_frames": total_occ_frames,
        "post_occ_recovered_episodes": total_rec_eps,
        "post_occ_recovery_rate_pct": round(post_rec_rate, 3) if post_rec_rate is not None else None,
        "post_occ_mean_iou_pct": round(float(sum(post_ious) / len(post_ious)), 3) if post_ious else None,
        "avg_fps": round(float(sum(r.avg_fps for r in seq_results) / n), 2),
        "pure_infer_fps": round(float(sum(r.pure_infer_fps for r in seq_results) / n), 2),
        "avg_gpu_ms": round(float(sum(r.avg_gpu_ms for r in seq_results) / n), 3),
        "skip_pct": round(float(sum(r.skip_pct for r in seq_results) / n), 2),
        "state_counts": state_totals,
        "curves": {
            "success_thresholds": [round(float(x), 4) for x in SUCCESS_THRESHOLDS],
            "success_curve": [round(float(x), 5) for x in mean_success_curve],
            "precision_thresholds": [round(float(x), 4) for x in PRECISION_THRESHOLDS],
            "precision_curve": [round(float(x), 5) for x in mean_prec_curve],
            "norm_precision_thresholds": [round(float(x), 4) for x in NORM_PRECISION_THRESHOLDS],
            "norm_precision_curve": [round(float(x), 5) for x in mean_norm_prec_curve],
        },
    }
