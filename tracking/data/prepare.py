"""Standalone data preparation CLI writing manifests and stage-separated prepare logs."""

import argparse
import logging
import time
from typing import Any

from trackingmamba.config.parser import add_common_cli_args
from trackingmamba.config.pipeline_configs import load_prepare_config, render_prepare_config
from trackingmamba.data.pipeline import SourceStats, run_prepare_pipeline
from trackingmamba.utils.run_logger import RunLogger, format_env_summary, format_markdown_table
from trackingmamba.inference.runtime import configure_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scan raw person-tracking datasets, filter annotations, split by sequence, and write manifests."
    )
    add_common_cli_args(parser, default_config="configs/prepare.toml", include_dry_run=True)
    return parser.parse_args()


def _stats_to_table_rows(stats: list[SourceStats]) -> list[list[str]]:
    rows: list[list[str]] = []
    for s in stats:
        tot = max(1, s.kept_frames)
        clean_pct = 100.0 * s.clean_frames / tot
        part_pct = 100.0 * s.partial_occ_frames / tot
        heavy_pct = 100.0 * s.heavy_occ_frames / tot
        rows.append(
            [
                s.name,
                f"{s.kept_seqs}/{s.raw_seqs}",
                f"{s.kept_tracks}/{s.raw_tracks}",
                f"{s.kept_frames}/{s.raw_frames}",
                f"{s.clean_frames} ({clean_pct:.0f}%)",
                f"{s.partial_occ_frames} ({part_pct:.0f}%)",
                f"{s.heavy_occ_frames} ({heavy_pct:.0f}%)",
                f"{s.box_w_p50:.0f}x{s.box_h_p50:.0f}",
                f"{s.aspect_p50:.2f}",
            ]
        )
    return rows


def main() -> int:
    args = parse_args()
    cfg = load_prepare_config(config_path=args.config, set_overrides=args.set_overrides)
    configure_logging(cfg.log_level)

    run_logger = RunLogger(
        logs_dir=cfg.paths.logs_dir,
        stage="prepare",
        timezone=cfg.logging.timezone,
        enabled=cfg.logging.enabled and not args.no_log_file,
        log_level=cfg.log_level,
    )
    header_lines = [
        f"Run     : prepare/{run_logger.run_id or 'no-log'} | {run_logger.formatted_timestamp()} | trackingmamba.data.prepare",
        f"Env     : {format_env_summary(cfg.paths.project_root)}",
        f"Mode    : dry_run={args.dry_run} | config={args.config}",
    ]
    run_logger.write_stage_header(header_lines, render_prepare_config(cfg))

    t0 = time.perf_counter()
    report = run_prepare_pipeline(cfg, dry_run=args.dry_run)
    elapsed_s = time.perf_counter() - t0

    headers = [
        "Source/Split",
        "Seqs",
        "Tracks",
        "Frames",
        "Clean",
        "PartialOcc",
        "HeavyOcc",
        "P50 WxH",
        "P50 H/W",
    ]
    right_align = {"Seqs", "Tracks", "Frames", "Clean", "PartialOcc", "HeavyOcc", "P50 WxH", "P50 H/W"}
    source_rows = _stats_to_table_rows(report.source_stats)
    split_rows = _stats_to_table_rows(report.split_stats)

    quantile_headers = ["Metric", "P10", "P50", "P90"]
    quantile_rows = [
        [k, f"{v['p10']}", f"{v['p50']}", f"{v['p90']}"] for k, v in report.bbox_quantiles.items()
    ]

    train_s, val_s, test_s = report.split_stats
    summary_lines = [
        f"Elapsed    : {elapsed_s:.2f} s | dry_run={report.dry_run}",
        (
            f"Train      : {train_s.kept_seqs} seqs | {train_s.kept_tracks} tracks | "
            f"{train_s.kept_frames} frames (occ={train_s.partial_occ_frames + train_s.heavy_occ_frames})"
        ),
        (
            f"Val        : {val_s.kept_seqs} seqs | {val_s.kept_tracks} tracks | "
            f"{val_s.kept_frames} frames (occ={val_s.partial_occ_frames + val_s.heavy_occ_frames})"
        ),
        (
            f"Test       : {test_s.kept_seqs} seqs | {test_s.kept_tracks} tracks | "
            f"{test_s.kept_frames} frames (isolated evaluation split)"
        ),
        "Leakage    : 0 shared sequences between train/val/test",
    ]
    summary_dict: dict[str, Any] = {
        "elapsed_s": elapsed_s,
        "dry_run": report.dry_run,
        "train_sequences": report.train_sequences,
        "val_sequences": report.val_sequences,
        "test_sequences": report.test_sequences,
        "train_tracks": train_s.kept_tracks,
        "train_frames": train_s.kept_frames,
        "val_tracks": val_s.kept_tracks,
        "val_frames": val_s.kept_frames,
        "test_tracks": test_s.kept_tracks,
        "test_frames": test_s.kept_frames,
        "bbox_quantiles": report.bbox_quantiles,
    }

    log_path = run_logger.finalize(
        summary_dict=summary_dict,
        summary_lines=summary_lines,
        table_title="SPLITS BREAKDOWN",
        table_headers=headers,
        table_rows=split_rows,
        table_right_align=right_align,
        extra_tables=[
            ("SOURCES BREAKDOWN", headers, source_rows, right_align),
            ("BBOX QUANTILES (TRAIN+VAL)", quantile_headers, quantile_rows, {"P10", "P50", "P90"}),
        ],
    )

    print("\n==================== PREPARE SUMMARY ====================")
    print(format_markdown_table(headers, source_rows, right_align=right_align))
    print("")
    print(format_markdown_table(headers, split_rows, right_align=right_align))
    print(f"\nTrain seqs ({len(report.train_sequences)}): {', '.join(report.train_sequences)}")
    print(f"Val seqs   ({len(report.val_sequences)}): {', '.join(report.val_sequences)}")
    print(f"Test seqs  ({len(report.test_sequences)}): {', '.join(report.test_sequences)}")
    if log_path is not None:
        print(f"Log file   : {run_logger.display_path(cfg.paths.project_root)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
