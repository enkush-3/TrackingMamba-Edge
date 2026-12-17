"""Small-to-Tiny distillation training loop, validation metrics, and descriptive checkpointing."""

from dataclasses import dataclass
import logging
import math
from pathlib import Path
import random
import re
import time
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from trackingmamba.config.loader import _rel_display_path
from trackingmamba.config.pipeline_configs import FinetuneS2TConfig, render_finetune_config
from trackingmamba.data.dataset import PersonPairDataset
from trackingmamba.exp.acceleration.precision import RuntimePolicy, apply_runtime_policy, resolve_runtime_policy
from trackingmamba.exp.distillation.distiller import SmallToTinyDistiller
from trackingmamba.exp.distillation.losses import S2TDistillationLoss, generalized_box_iou
from trackingmamba.inference.runtime import (
    amp_autocast,
    get_peak_vram_mb,
    make_grad_scaler,
    reset_peak_vram,
    select_device,
)
from trackingmamba.processing.box_ops import box_cxcywh_to_xyxy

logger = logging.getLogger(__name__)
_RUN_DIR_RE = re.compile(r"^[1-9][0-9]*$")


@dataclass
class EpochRecord:
    """Per-epoch training & validation metrics for summary and RunLogger table."""

    epoch: int
    stage: str
    head_lr: float
    backbone_lr: float
    train_loss: float
    train_focal: float
    train_l1: float
    train_giou: float
    train_kd_score: float
    train_kd_box: float
    train_kd_feat: float
    val_loss: float
    val_iou: float
    val_op50: float
    val_center_err_px: float
    peak_vram_mb: float
    elapsed_s: float
    checkpoint_name: str


@dataclass
class TrainResult:
    """Overall training run summary returned to the CLI."""

    policy: RuntimePolicy
    device: torch.device
    teacher_params: int
    student_params: int
    projector_params: int
    epochs: list[EpochRecord]
    best_val_iou: float
    best_checkpoint_path: Optional[Path]
    saved_checkpoints: list[Path]
    total_elapsed_s: float
    run_number: int
    run_dir: Path
    models_dir: Path


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cosine_lr(base_lr: float, step_idx: int, total_steps: int, min_lr_ratio: float) -> float:
    if total_steps <= 1:
        return base_lr
    progress = max(0.0, min(1.0, step_idx / float(total_steps - 1)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def allocate_s2t_run_dir(base_dir: Path) -> tuple[int, Path, Path]:
    """Atomically allocate the next 1-indexed `<base_dir>/<N>/models` directory for a Small-to-Tiny distillation run."""
    base_dir.mkdir(parents=True, exist_ok=True)
    max_n = 0
    for entry in base_dir.iterdir():
        if entry.is_dir():
            match = _RUN_DIR_RE.match(entry.name)
            if match:
                max_n = max(max_n, int(match.group(0)))

    candidate = max_n + 1
    while True:
        run_dir = base_dir / str(candidate)
        try:
            run_dir.mkdir(exist_ok=False)
            models_dir = run_dir / "models"
            models_dir.mkdir(parents=True, exist_ok=True)
            return candidate, run_dir, models_dir
        except FileExistsError:
            candidate += 1


def _format_descriptive_ckpt_path(
    output_dir: Path,
    epoch: int,
    val_iou: float,
    eff_bs: int,
) -> Path:
    """Build a unique, non-overwriting descriptive student checkpoint filename."""
    output_dir.mkdir(parents=True, exist_ok=True)
    iou_pct_str = f"{val_iou * 100.0:05.2f}".replace(".", "p")
    base_stem = f"vim-tiny_s2t_ep{epoch:03d}_iou{iou_pct_str}_bs{eff_bs}"
    candidate = output_dir / f"{base_stem}.pth"
    if not candidate.exists():
        return candidate
    rev = 2
    while True:
        alt = output_dir / f"{base_stem}_r{rev}.pth"
        if not alt.exists():
            return alt
        rev += 1


class S2TTrainer:
    """Executes Small-to-Tiny (Vim-Small -> Vim-Tiny) distillation fine-tuning."""

    def __init__(
        self,
        cfg: FinetuneS2TConfig,
        smoke_test: bool = False,
        max_train_batches: Optional[int] = None,
        max_val_batches: Optional[int] = None,
    ) -> None:
        self.cfg = cfg
        self.smoke_test = smoke_test
        self.max_train_batches = max_train_batches
        self.max_val_batches = max_val_batches

        _seed_everything(cfg.train.seed)
        self.device = select_device(cfg.train.device)
        self.policy = resolve_runtime_policy(self.device, cfg.train.precision)
        apply_runtime_policy(self.policy)

        self.distiller = SmallToTinyDistiller(cfg, device=self.device)
        self.criterion = S2TDistillationLoss(cfg.loss)

        student_tracker_cfg = self.distiller.student_app_cfg.tracker
        feat_sz = int(student_tracker_cfg.search_size // self.distiller.student_app_cfg.model.stride)
        self.search_size = int(student_tracker_cfg.search_size)

        train_samples = min(cfg.data.samples_per_epoch, max(cfg.train.batch_size * 4, 8)) if smoke_test else cfg.data.samples_per_epoch
        val_samples = min(cfg.data.val_samples, max(cfg.train.batch_size * 2, 4)) if smoke_test else cfg.data.val_samples
        num_workers = 0 if smoke_test else cfg.data.num_workers

        self.train_dataset = PersonPairDataset(
            manifest_path=cfg.data.train_manifest,
            data_dir=cfg.paths.data_dir,
            samples_per_epoch=train_samples,
            template_size=student_tracker_cfg.template_size,
            search_size=student_tracker_cfg.search_size,
            template_factor=student_tracker_cfg.template_factor,
            search_factor=student_tracker_cfg.search_factor,
            feat_sz=feat_sz,
            max_frame_gap=cfg.data.max_frame_gap,
            occlusion_sample_weight=cfg.data.occlusion_sample_weight,
            template_jitter=cfg.data.template_jitter,
            search_jitter=cfg.data.search_jitter,
            search_scale_jitter=cfg.data.search_scale_jitter,
            color_jitter=cfg.data.color_jitter,
            horizontal_flip=cfg.data.horizontal_flip,
            is_train=True,
            seed=cfg.train.seed,
        )
        self.val_dataset = PersonPairDataset(
            manifest_path=cfg.data.val_manifest,
            data_dir=cfg.paths.data_dir,
            samples_per_epoch=val_samples,
            template_size=student_tracker_cfg.template_size,
            search_size=student_tracker_cfg.search_size,
            template_factor=student_tracker_cfg.template_factor,
            search_factor=student_tracker_cfg.search_factor,
            feat_sz=feat_sz,
            max_frame_gap=cfg.data.max_frame_gap,
            occlusion_sample_weight=1.0,
            is_train=False,
            seed=cfg.train.seed + 1000,
        )

        pin_mem = self.device.type == "cuda"
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=cfg.train.batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_mem,
            drop_last=len(self.train_dataset) >= cfg.train.batch_size,
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=cfg.train.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_mem,
            drop_last=False,
        )

        self._use_scaler = self.policy.use_amp and self.policy.dtype == torch.float16
        self.scaler = make_grad_scaler(enabled=self._use_scaler)
        self.epoch_records: list[EpochRecord] = []
        self.saved_records: list[tuple[float, Path]] = []
        self.best_val_iou: float = -1.0
        self.best_ckpt_path: Optional[Path] = None
        self.run_number, self.run_dir, self.models_dir = allocate_s2t_run_dir(
            cfg.train.checkpoint_output_dir
        )

    def _amp_context(self):
        return amp_autocast(self.device, self.policy)

    def _build_optimizer(self, head_lr: float, backbone_lr: float) -> torch.optim.Optimizer:
        groups = self.distiller.build_param_groups(
            head_lr=head_lr,
            backbone_lr=backbone_lr,
            weight_decay=self.cfg.optimizer.weight_decay,
        )
        if self.cfg.optimizer.name == "adamw":
            return torch.optim.AdamW(groups)
        if self.cfg.optimizer.name == "adam":
            return torch.optim.Adam(groups)
        raise ValueError(f"Unsupported optimizer '{self.cfg.optimizer.name}'. Expected adamw or adam.")

    def _set_optimizer_lrs(self, optimizer: torch.optim.Optimizer, head_lr: float, backbone_lr: float) -> None:
        for group in optimizer.param_groups:
            group["lr"] = backbone_lr if group.get("group") == "backbone" else head_lr

    def _train_one_epoch(
        self,
        epoch: int,
        optimizer: torch.optim.Optimizer,
    ) -> dict[str, float]:
        self.distiller.train()
        accum = self.cfg.train.grad_accum_steps
        optimizer.zero_grad(set_to_none=True)

        sums: dict[str, float] = {
            "total": 0.0,
            "focal": 0.0,
            "l1": 0.0,
            "giou": 0.0,
            "kd_score": 0.0,
            "kd_box": 0.0,
            "kd_feat": 0.0,
            "sup_iou": 0.0,
        }
        valid_batches = 0
        micro_since_step = 0
        trainable_params = self.distiller.trainable_parameters()

        for step_idx, batch in enumerate(self.train_loader, start=1):
            if self.max_train_batches is not None and step_idx > self.max_train_batches:
                break

            template = batch["template"].to(self.device, non_blocking=True)
            search = batch["search"].to(self.device, non_blocking=True)
            gt_bbox = batch["gt_bbox"].to(self.device, non_blocking=True)
            gt_score_map = batch["gt_score_map"].to(self.device, non_blocking=True)

            with self._amp_context():
                student_out, teacher_out = self.distiller(template, search, gt_score_map)
                loss, comps = self.criterion(student_out, teacher_out, gt_bbox, gt_score_map)

            if not torch.isfinite(loss):
                logger.warning("Epoch %d step %d: non-finite loss detected; skipping micro-batch.", epoch, step_idx)
                optimizer.zero_grad(set_to_none=True)
                micro_since_step = 0
                continue

            scaled_loss = loss / float(accum)
            if self._use_scaler:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            micro_since_step += 1
            valid_batches += 1
            for k in sums:
                sums[k] += comps[k]

            if micro_since_step >= accum:
                if self.cfg.train.grad_clip_norm > 0.0:
                    if self._use_scaler:
                        self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, self.cfg.train.grad_clip_norm)
                if self._use_scaler:
                    self.scaler.step(optimizer)
                    self.scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                micro_since_step = 0

        if micro_since_step > 0:
            if self.cfg.train.grad_clip_norm > 0.0:
                if self._use_scaler:
                    self.scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, self.cfg.train.grad_clip_norm)
            if self._use_scaler:
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        denom = float(max(1, valid_batches))
        return {k: v / denom for k, v in sums.items()}

    @torch.no_grad()
    def _validate(self) -> dict[str, float]:
        self.distiller.eval()
        total_loss = 0.0
        total_iou = 0.0
        total_op50 = 0.0
        total_center_err = 0.0
        total_samples = 0
        num_batches = 0

        for step_idx, batch in enumerate(self.val_loader, start=1):
            if self.max_val_batches is not None and step_idx > self.max_val_batches:
                break

            template = batch["template"].to(self.device, non_blocking=True)
            search = batch["search"].to(self.device, non_blocking=True)
            gt_bbox = batch["gt_bbox"].to(self.device, non_blocking=True)
            gt_score_map = batch["gt_score_map"].to(self.device, non_blocking=True)

            with self._amp_context():
                student_out, teacher_out = self.distiller(template, search, gt_score_map)
                loss, _ = self.criterion(student_out, teacher_out, gt_bbox, gt_score_map)

            # Evaluate using student's OWN predicted score peak (true inference decoding!)
            pred_box = student_out["pred_boxes_peak"].float()
            gt_f32 = gt_bbox.float()
            iou, _ = generalized_box_iou(box_cxcywh_to_xyxy(pred_box), box_cxcywh_to_xyxy(gt_f32))
            center_err_px = torch.linalg.norm((pred_box[:, :2] - gt_f32[:, :2]) * float(self.search_size), dim=-1)

            bs = int(template.shape[0])
            total_loss += float(loss.item())
            total_iou += float(iou.sum().item())
            total_op50 += float((iou >= 0.50).float().sum().item())
            total_center_err += float(center_err_px.sum().item())
            total_samples += bs
            num_batches += 1

        denom_samples = float(max(1, total_samples))
        return {
            "val_loss": total_loss / float(max(1, num_batches)),
            "val_iou": total_iou / denom_samples,
            "val_op50": 100.0 * total_op50 / denom_samples,
            "val_center_err_px": total_center_err / denom_samples,
        }

    def _save_student_checkpoint(
        self,
        epoch: int,
        val_metrics: dict[str, float],
        train_metrics: dict[str, float],
        head_lr: float,
        backbone_lr: float,
        saved_records: list[tuple[float, Path]],
    ) -> Path:
        ckpt_path = _format_descriptive_ckpt_path(
            output_dir=self.models_dir,
            epoch=epoch,
            val_iou=val_metrics["val_iou"],
            eff_bs=self.cfg.train.effective_batch_size,
        )
        payload = {
            "net": self.distiller.clean_student_state_dict(),
            "meta": {
                "model_name": self.distiller.student_app_cfg.model.name,
                "backbone": self.distiller.student_app_cfg.model.backbone,
                "embed_dim": int(self.distiller.student.backbone.embed_dim),
                "head_channels": int(self.cfg.student.head_channels),
                "mode": "s2t",
                "run_number": int(self.run_number),
                "checkpoint_dir": _rel_display_path(self.models_dir, self.cfg.paths.project_root),
                "epoch": int(epoch),
                "effective_batch_size": int(self.cfg.train.effective_batch_size),
                "batch_size": int(self.cfg.train.batch_size),
                "grad_accum_steps": int(self.cfg.train.grad_accum_steps),
                "head_lr": float(head_lr),
                "backbone_lr": float(backbone_lr),
                "train_metrics": {k: round(v, 5) for k, v in train_metrics.items()},
                "val_metrics": {k: round(v, 5) for k, v in val_metrics.items()},
                "teacher_checkpoint": self.cfg.teacher.checkpoint.name,
                "student_init_backbone": self.cfg.student.pretrained_backbone.name,
                "precision": self.policy.precision_label,
                "gpu_name": self.policy.gpu_name,
                "config_snapshot": render_finetune_config(self.cfg),
            },
        }
        torch.save(payload, ckpt_path)
        saved_records.append((val_metrics["val_iou"], ckpt_path))
        logger.info(
            "Saved clean student checkpoint (run=%d): %s (val_iou=%.4f, params=%.2fM, no projector keys)",
            self.run_number,
            _rel_display_path(ckpt_path, self.cfg.paths.project_root),
            val_metrics["val_iou"],
            self.distiller.student_params / 1e6,
        )

        # Enforce keep_top_k_checkpoints strictly among checkpoints saved in this run
        keep_k = self.cfg.train.keep_top_k_checkpoints
        if len(saved_records) > keep_k:
            saved_records.sort(key=lambda item: item[0], reverse=True)
            while len(saved_records) > keep_k:
                dropped_iou, dropped_path = saved_records.pop()
                if dropped_path.is_file():
                    dropped_path.unlink()
                    logger.info(
                        "Pruned checkpoint beyond top-%d: %s (val_iou=%.4f)",
                        keep_k,
                        dropped_path.name,
                        dropped_iou,
                    )
        return ckpt_path

    def fit(self) -> TrainResult:
        """Run full 2-stage Small-to-Tiny distillation training loop."""
        total_epochs = 1 if self.smoke_test else self.cfg.train.total_epochs
        warmup_epochs = 0 if self.smoke_test else self.cfg.train.head_warmup_epochs

        self.epoch_records = []
        self.saved_records = []
        self.best_val_iou = -1.0
        self.best_ckpt_path = None

        optimizer: Optional[torch.optim.Optimizer] = None
        prev_stage_frozen: Optional[bool] = None
        t_run0 = time.perf_counter()

        try:
            for epoch in range(1, total_epochs + 1):
                t_ep0 = time.perf_counter()
                reset_peak_vram(self.device)

                stage_label = self.distiller.configure_stage(
                    epoch=epoch,
                    head_warmup_epochs=warmup_epochs,
                    unfreeze_last_n_blocks=self.cfg.train.unfreeze_last_n_blocks,
                )

                # Compute cosine LRs
                if self.cfg.optimizer.scheduler == "cosine":
                    head_lr = _cosine_lr(
                        self.cfg.optimizer.head_lr,
                        epoch - 1,
                        total_epochs,
                        self.cfg.optimizer.min_lr_ratio,
                    )
                    if epoch <= warmup_epochs:
                        backbone_lr = 0.0
                    else:
                        stage2_total = max(1, total_epochs - warmup_epochs)
                        backbone_lr = _cosine_lr(
                            self.cfg.optimizer.backbone_lr,
                            epoch - warmup_epochs - 1,
                            stage2_total,
                            self.cfg.optimizer.min_lr_ratio,
                        )
                else:
                    head_lr = self.cfg.optimizer.head_lr
                    backbone_lr = 0.0 if epoch <= warmup_epochs else self.cfg.optimizer.backbone_lr

                # Rebuild optimizer on first epoch or when freeze stage transitions (Stage 1 -> Stage 2)
                curr_frozen = self.distiller._backbone_frozen
                if optimizer is None or prev_stage_frozen != curr_frozen:
                    optimizer = self._build_optimizer(head_lr=head_lr, backbone_lr=backbone_lr)
                    prev_stage_frozen = curr_frozen
                else:
                    self._set_optimizer_lrs(optimizer, head_lr=head_lr, backbone_lr=backbone_lr)

                train_metrics = self._train_one_epoch(epoch=epoch, optimizer=optimizer)
                val_metrics = self._validate()
                peak_vram = get_peak_vram_mb(self.device)
                elapsed_ep = time.perf_counter() - t_ep0

                ckpt_name = "-"
                should_save = (
                    self.smoke_test
                    or (epoch % self.cfg.train.save_every_n_epochs == 0)
                    or (epoch == total_epochs)
                    or (val_metrics["val_iou"] > self.best_val_iou)
                )
                if should_save:
                    saved_path = self._save_student_checkpoint(
                        epoch=epoch,
                        val_metrics=val_metrics,
                        train_metrics=train_metrics,
                        head_lr=head_lr,
                        backbone_lr=backbone_lr,
                        saved_records=self.saved_records,
                    )
                    ckpt_name = saved_path.name
                    if val_metrics["val_iou"] > self.best_val_iou:
                        self.best_val_iou = val_metrics["val_iou"]
                        self.best_ckpt_path = saved_path

                stage_short = "S1-Warmup" if curr_frozen else "S2-Finetune"
                rec = EpochRecord(
                    epoch=epoch,
                    stage=stage_short,
                    head_lr=head_lr,
                    backbone_lr=backbone_lr,
                    train_loss=train_metrics["total"],
                    train_focal=train_metrics["focal"],
                    train_l1=train_metrics["l1"],
                    train_giou=train_metrics["giou"],
                    train_kd_score=train_metrics["kd_score"],
                    train_kd_box=train_metrics["kd_box"],
                    train_kd_feat=train_metrics["kd_feat"],
                    val_loss=val_metrics["val_loss"],
                    val_iou=val_metrics["val_iou"],
                    val_op50=val_metrics["val_op50"],
                    val_center_err_px=val_metrics["val_center_err_px"],
                    peak_vram_mb=peak_vram,
                    elapsed_s=elapsed_ep,
                    checkpoint_name=ckpt_name,
                )
                self.epoch_records.append(rec)

                logger.info(
                    "Ep %03d/%03d [%s] | tr_loss=%.4f (foc=%.3f l1=%.3f giou=%.3f kd_s=%.3f kd_b=%.3f kd_f=%.3f) | "
                    "val_loss=%.4f | val_iou=%.4f | OP50=%.1f%% | c_err=%.1fpx | VRAM=%.0fMB | %.1fs | %s",
                    epoch,
                    total_epochs,
                    stage_short,
                    rec.train_loss,
                    rec.train_focal,
                    rec.train_l1,
                    rec.train_giou,
                    rec.train_kd_score,
                    rec.train_kd_box,
                    rec.train_kd_feat,
                    rec.val_loss,
                    rec.val_iou,
                    rec.val_op50,
                    rec.val_center_err_px,
                    rec.peak_vram_mb,
                    rec.elapsed_s,
                    stage_label,
                )
        except KeyboardInterrupt:
            logger.warning("Training interrupted by user (KeyboardInterrupt); finalizing log with completed epochs.")

        total_elapsed = time.perf_counter() - t_run0
        kept_paths = [p for _, p in sorted(self.saved_records, key=lambda item: item[0], reverse=True)]
        return TrainResult(
            policy=self.policy,
            device=self.device,
            teacher_params=self.distiller.teacher_params,
            student_params=self.distiller.student_params,
            projector_params=self.distiller.projector_params,
            epochs=self.epoch_records,
            best_val_iou=max(0.0, self.best_val_iou),
            best_checkpoint_path=self.best_ckpt_path,
            saved_checkpoints=kept_paths,
            total_elapsed_s=total_elapsed,
            run_number=self.run_number,
            run_dir=self.run_dir,
            models_dir=self.models_dir,
        )
