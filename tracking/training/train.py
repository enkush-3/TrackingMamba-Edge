"""Small-to-Tiny (Vim-Small -> Vim-Tiny) distillation fine-tuning CLI with stage logging."""

import argparse
import logging
from typing import Any

from trackingmamba.config.loader import _rel_display_path
from trackingmamba.config.parser import add_common_cli_args
from trackingmamba.config.pipeline_configs import load_finetune_config, render_finetune_config
from trackingmamba.training.trainer import S2TTrainer
from trackingmamba.utils.run_logger import (
    RunLogger,
    format_env_summary,
    format_gpu_summary,
    format_markdown_table,
)
from trackingmamba.inference.runtime import configure_logging

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Vim-Tiny via Small-to-Tiny (Vim-Small -> Vim-Tiny) knowledge distillation."
    )
    add_common_cli_args(parser, default_config="configs/finetune_s2t.toml")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 1-epoch smoke test (few batches) to validate pipeline and checkpoint reload.",
    )
    parser.add_argument("--max-train-batches", type=int, default=None, help="Optional cap on train batches per epoch.")
    parser.add_argument("--max-val-batches", type=int, default=None, help="Optional cap on val batches per epoch.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = load_finetune_config(config_path=args.config, set_overrides=args.set_overrides)
    configure_logging(cfg.log_level)

    max_tr = args.max_train_batches if args.max_train_batches is not None else (4 if args.smoke_test else None)
    max_va = args.max_val_batches if args.max_val_batches is not None else (2 if args.smoke_test else None)

    run_logger = RunLogger(
        logs_dir=cfg.paths.logs_dir,
        stage="finetune",
        timezone=cfg.logging.timezone,
        enabled=cfg.logging.enabled and not args.no_log_file,
        log_level=cfg.log_level,
    )

    trainer = S2TTrainer(
        cfg=cfg,
        smoke_test=args.smoke_test,
        max_train_batches=max_tr,
        max_val_batches=max_va,
    )
    models_dir_rel = _rel_display_path(trainer.models_dir, cfg.paths.project_root)

    header_lines = [
        f"Run     : finetune/{run_logger.run_id or 'no-log'} | {run_logger.formatted_timestamp()} | trackingmamba.training.train",
        f"Output  : run #{trainer.run_number} | {models_dir_rel}",
        f"Env     : {format_env_summary(cfg.paths.project_root)}",
        f"GPU     : {format_gpu_summary(trainer.policy, trainer.device)}",
        (
            f"Teacher : {trainer.distiller.teacher_app_cfg.model.name} "
            f"({trainer.distiller.teacher_params / 1e6:.2f}M, frozen={cfg.teacher.freeze}) | "
            f"{cfg.teacher.checkpoint.name}"
        ),
        (
            f"Student : {trainer.distiller.student_app_cfg.model.name} "
            f"({trainer.distiller.student_params / 1e6:.2f}M, head={cfg.student.head_channels}ch) | "
            f"init={cfg.student.pretrained_backbone.name} | "
            f"kd_proj={trainer.distiller.projector_params / 1e6:.2f}M (train-only)"
        ),
        (
            f"Data    : train={len(trainer.train_dataset)} pairs ({len(trainer.train_dataset.tracks)} tracks) | "
            f"val={len(trainer.val_dataset)} pairs ({len(trainer.val_dataset.tracks)} tracks) | "
            f"smoke_test={args.smoke_test}"
        ),
    ]
    run_logger.write_stage_header(header_lines, render_finetune_config(cfg))

    logger.info(
        "Starting Small-to-Tiny distillation | run=#%d | out=%s | eff_bs=%d (%dx%d) | prec=%s | epochs=%s | smoke_test=%s",
        trainer.run_number,
        models_dir_rel,
        cfg.train.effective_batch_size,
        cfg.train.batch_size,
        cfg.train.grad_accum_steps,
        trainer.policy.precision_label,
        1 if args.smoke_test else cfg.train.total_epochs,
        args.smoke_test,
    )

    result = trainer.fit()

    headers = [
        "Ep",
        "Stage",
        "HeadLR",
        "BBLR",
        "TrLoss",
        "TrFoc",
        "TrBox",
        "TrKD",
        "ValLoss",
        "ValIoU",
        "OP50%",
        "CErr",
        "VRAM",
        "Sec",
        "Checkpoint",
    ]
    right_align = {
        "Ep",
        "HeadLR",
        "BBLR",
        "TrLoss",
        "TrFoc",
        "TrBox",
        "TrKD",
        "ValLoss",
        "ValIoU",
        "OP50%",
        "CErr",
        "VRAM",
        "Sec",
    }
    epoch_rows: list[list[str]] = []
    for rec in result.epochs:
        tr_box = rec.train_l1 + rec.train_giou
        tr_kd = rec.train_kd_score + rec.train_kd_box + rec.train_kd_feat
        epoch_rows.append(
            [
                str(rec.epoch),
                rec.stage,
                f"{rec.head_lr:.1e}",
                f"{rec.backbone_lr:.1e}",
                f"{rec.train_loss:.3f}",
                f"{rec.train_focal:.3f}",
                f"{tr_box:.3f}",
                f"{tr_kd:.3f}",
                f"{rec.val_loss:.3f}",
                f"{rec.val_iou:.4f}",
                f"{rec.val_op50:.1f}",
                f"{rec.val_center_err_px:.1f}",
                f"{rec.peak_vram_mb:.0f}",
                f"{rec.elapsed_s:.1f}",
                rec.checkpoint_name,
            ]
        )

    best_name = result.best_checkpoint_path.name if result.best_checkpoint_path is not None else "none"
    best_display = (
        _rel_display_path(result.best_checkpoint_path, cfg.paths.project_root)
        if result.best_checkpoint_path is not None
        else "none"
    )
    summary_lines = [
        (
            f"Models     : Teacher={trainer.distiller.teacher_app_cfg.model.name} ({result.teacher_params / 1e6:.2f}M) -> "
            f"Student={trainer.distiller.student_app_cfg.model.name} ({result.student_params / 1e6:.2f}M)"
        ),
        (
            f"Runtime    : {result.policy.precision_label} | {result.policy.gpu_name} | "
            f"eff_bs={cfg.train.effective_batch_size} | elapsed={result.total_elapsed_s:.1f}s | smoke={args.smoke_test}"
        ),
        f"Run Dir    : Small-to-Tiny distillation #{result.run_number} | {models_dir_rel}",
        f"Best Val   : val_iou={result.best_val_iou:.4f} | ckpt={best_display}",
        f"Saved TopK : {[p.name for p in result.saved_checkpoints]}",
    ]
    summary_dict: dict[str, Any] = {
        "mode": "s2t",
        "s2t_run_number": result.run_number,
        "models_dir": models_dir_rel,
        "smoke_test": args.smoke_test,
        "precision": result.policy.precision_label,
        "gpu_name": result.policy.gpu_name,
        "teacher_params_m": result.teacher_params / 1e6,
        "student_params_m": result.student_params / 1e6,
        "effective_batch_size": cfg.train.effective_batch_size,
        "epochs_completed": len(result.epochs),
        "best_val_iou": result.best_val_iou,
        "best_checkpoint": best_name,
        "best_checkpoint_path": best_display,
        "saved_checkpoints": [p.name for p in result.saved_checkpoints],
        "total_elapsed_s": result.total_elapsed_s,
    }

    log_path = run_logger.finalize(
        summary_dict=summary_dict,
        summary_lines=summary_lines,
        table_title="EPOCHS METRICS TABLE",
        table_headers=headers,
        table_rows=epoch_rows,
        table_right_align=right_align,
    )

    print("\n==================== SMALL-TO-TINY DISTILLATION SUMMARY ====================")
    print(format_markdown_table(headers, epoch_rows, right_align=right_align))
    print(f"\nModels Dir     : {models_dir_rel} (run #{result.run_number})")
    print(f"Best Checkpoint: {best_display} (val_iou={result.best_val_iou:.4f})")
    if log_path is not None:
        print(f"Log file       : {run_logger.display_path(cfg.paths.project_root)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
