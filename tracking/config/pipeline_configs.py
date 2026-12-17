"""Typed configuration dataclasses and loaders for `prepare` and `finetune_s2t` stages."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Optional, Sequence, Union

from trackingmamba.config.loader import (
    PROJECT_ROOT,
    LoggingConfig,
    _read_toml,
    _rel_display_path,
    _resolve_config_file,
    _resolve_project_path,
)
from trackingmamba.config.parser import apply_set_overrides


@dataclass(frozen=True)
class PreparePathsConfig:
    project_root: Path
    data_dir: Path
    output_manifest_dir: Path
    logs_dir: Path


@dataclass(frozen=True)
class PrepareDatasetsConfig:
    train_val_sources: tuple[str, ...]
    test_sources: tuple[str, ...]
    raw_subdir: str


@dataclass(frozen=True)
class PrepareFilterConfig:
    min_visibility: float
    max_visibility: float
    min_box_w: float
    min_box_h: float
    min_box_area_ratio: float
    min_seq_len: int


@dataclass(frozen=True)
class PrepareSplitConfig:
    val_split_ratio: float
    seed: int


@dataclass(frozen=True)
class OcclusionBucketsConfig:
    clean_min_vis: float
    partial_min_vis: float


@dataclass(frozen=True)
class PrepareConfig:
    paths: PreparePathsConfig
    logging: LoggingConfig
    log_level: str
    datasets: PrepareDatasetsConfig
    filter: PrepareFilterConfig
    split: PrepareSplitConfig
    occlusion_buckets: OcclusionBucketsConfig


@dataclass(frozen=True)
class FinetunePathsConfig:
    project_root: Path
    data_dir: Path
    logs_dir: Path


@dataclass(frozen=True)
class TeacherConfig:
    config: Path
    checkpoint: Path
    freeze: bool


@dataclass(frozen=True)
class StudentConfig:
    config: Path
    pretrained_backbone: Path
    head_channels: int


@dataclass(frozen=True)
class FinetuneDataConfig:
    train_manifest: Path
    val_manifest: Path
    samples_per_epoch: int
    val_samples: int
    max_frame_gap: int
    occlusion_sample_weight: float
    num_workers: int
    template_jitter: float
    search_jitter: float
    search_scale_jitter: float
    color_jitter: float
    horizontal_flip: float


@dataclass(frozen=True)
class FinetuneTrainConfig:
    device: str
    precision: str
    batch_size: int
    grad_accum_steps: int
    total_epochs: int
    head_warmup_epochs: int
    unfreeze_last_n_blocks: Union[str, int]
    grad_clip_norm: float
    save_every_n_epochs: int
    keep_top_k_checkpoints: int
    seed: int
    checkpoint_output_dir: Path

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.grad_accum_steps


@dataclass(frozen=True)
class FinetuneOptimizerConfig:
    name: str
    head_lr: float
    backbone_lr: float
    weight_decay: float
    scheduler: str
    min_lr_ratio: float


@dataclass(frozen=True)
class FinetuneLossConfig:
    focal_weight: float
    l1_weight: float
    giou_weight: float
    kd_score_weight: float
    kd_box_weight: float
    kd_feat_weight: float
    kd_temperature: float


@dataclass(frozen=True)
class FinetuneS2TConfig:
    paths: FinetunePathsConfig
    logging: LoggingConfig
    log_level: str
    teacher: TeacherConfig
    student: StudentConfig
    data: FinetuneDataConfig
    train: FinetuneTrainConfig
    optimizer: FinetuneOptimizerConfig
    loss: FinetuneLossConfig


def load_prepare_config(
    config_path: Union[str, Path] = "configs/prepare.toml",
    set_overrides: Optional[Sequence[str]] = None,
) -> PrepareConfig:
    """Load and validate PrepareConfig with optional repeatable `--set` overrides."""
    raw = _read_toml(_resolve_config_file(config_path))
    if set_overrides:
        raw = apply_set_overrides(raw, set_overrides)

    p = raw["paths"]
    data_dir_raw = os.environ.get("TRACKINGMAMBA_DATA_DIR", p["data_dir"])
    logs_dir_raw = os.environ.get("TRACKINGMAMBA_LOGS_DIR", p.get("logs_dir", "logs"))
    paths_cfg = PreparePathsConfig(
        project_root=PROJECT_ROOT,
        data_dir=_resolve_project_path(data_dir_raw),
        output_manifest_dir=_resolve_project_path(p["output_manifest_dir"]),
        logs_dir=_resolve_project_path(logs_dir_raw),
    )

    log_raw = raw.get("logging", {})
    logging_cfg = LoggingConfig(
        enabled=bool(log_raw.get("enabled", True)),
        timezone=str(log_raw.get("timezone", "Asia/Ulaanbaatar")),
    )
    log_level = str(log_raw.get("log_level", "INFO")).upper()

    ds = raw["datasets"]
    datasets_cfg = PrepareDatasetsConfig(
        train_val_sources=tuple(str(s).lower() for s in ds.get("train_val_sources", ["mot17", "mot20"])),
        test_sources=tuple(str(s).lower() for s in ds.get("test_sources", ["lasot_person"])),
        raw_subdir=str(ds.get("raw_subdir", "raw")),
    )

    fl = raw["filter"]
    filter_cfg = PrepareFilterConfig(
        min_visibility=float(fl["min_visibility"]),
        max_visibility=float(fl.get("max_visibility", 1.0)),
        min_box_w=float(fl["min_box_w"]),
        min_box_h=float(fl["min_box_h"]),
        min_box_area_ratio=float(fl["min_box_area_ratio"]),
        min_seq_len=max(2, int(fl["min_seq_len"])),
    )

    sp = raw["split"]
    split_cfg = PrepareSplitConfig(
        val_split_ratio=float(sp["val_split_ratio"]),
        seed=int(sp["seed"]),
    )

    ob = raw.get("occlusion_buckets", {})
    occ_cfg = OcclusionBucketsConfig(
        clean_min_vis=float(ob.get("clean_min_vis", 0.70)),
        partial_min_vis=float(ob.get("partial_min_vis", 0.30)),
    )

    return PrepareConfig(
        paths=paths_cfg,
        logging=logging_cfg,
        log_level=log_level,
        datasets=datasets_cfg,
        filter=filter_cfg,
        split=split_cfg,
        occlusion_buckets=occ_cfg,
    )


def load_finetune_config(
    config_path: Union[str, Path] = "configs/finetune_s2t.toml",
    set_overrides: Optional[Sequence[str]] = None,
) -> FinetuneS2TConfig:
    """Load and validate FinetuneS2TConfig with optional repeatable `--set` overrides."""
    raw = _read_toml(_resolve_config_file(config_path))
    if set_overrides:
        raw = apply_set_overrides(raw, set_overrides)

    p = raw["paths"]
    data_dir_raw = os.environ.get("TRACKINGMAMBA_DATA_DIR", p["data_dir"])
    logs_dir_raw = os.environ.get("TRACKINGMAMBA_LOGS_DIR", p.get("logs_dir", "logs"))
    paths_cfg = FinetunePathsConfig(
        project_root=PROJECT_ROOT,
        data_dir=_resolve_project_path(data_dir_raw),
        logs_dir=_resolve_project_path(logs_dir_raw),
    )

    log_raw = raw.get("logging", {})
    logging_cfg = LoggingConfig(
        enabled=bool(log_raw.get("enabled", True)),
        timezone=str(log_raw.get("timezone", "Asia/Ulaanbaatar")),
    )
    log_level = str(log_raw.get("log_level", "INFO")).upper()

    t = raw["teacher"]
    teacher_cfg = TeacherConfig(
        config=_resolve_config_file(t["config"]),
        checkpoint=_resolve_project_path(t["checkpoint"]),
        freeze=bool(t.get("freeze", True)),
    )

    s = raw["student"]
    student_cfg = StudentConfig(
        config=_resolve_config_file(s["config"]),
        pretrained_backbone=_resolve_project_path(s["pretrained_backbone"]),
        head_channels=int(s.get("head_channels", 128)),
    )

    d = raw["data"]
    data_cfg = FinetuneDataConfig(
        train_manifest=_resolve_project_path(d["train_manifest"]),
        val_manifest=_resolve_project_path(d["val_manifest"]),
        samples_per_epoch=max(1, int(d["samples_per_epoch"])),
        val_samples=max(1, int(d.get("val_samples", 600))),
        max_frame_gap=max(1, int(d["max_frame_gap"])),
        occlusion_sample_weight=float(d.get("occlusion_sample_weight", 2.0)),
        num_workers=max(0, int(d.get("num_workers", 4))),
        template_jitter=float(d.get("template_jitter", 0.05)),
        search_jitter=float(d.get("search_jitter", 0.35)),
        search_scale_jitter=float(d.get("search_scale_jitter", 0.25)),
        color_jitter=float(d.get("color_jitter", 0.20)),
        horizontal_flip=float(d.get("horizontal_flip", 0.5)),
    )

    tr = raw["train"]
    unfreeze_raw = tr.get("unfreeze_last_n_blocks", "all")
    unfreeze_val: Union[str, int] = "all" if str(unfreeze_raw).lower() == "all" else int(unfreeze_raw)
    device_val = os.environ.get("TRACKINGMAMBA_DEVICE", tr.get("device", "auto"))
    train_cfg = FinetuneTrainConfig(
        device=str(device_val),
        precision=str(tr.get("precision", "auto")).lower(),
        batch_size=max(1, int(tr["batch_size"])),
        grad_accum_steps=max(1, int(tr.get("grad_accum_steps", 1))),
        total_epochs=max(1, int(tr["total_epochs"])),
        head_warmup_epochs=max(0, int(tr.get("head_warmup_epochs", 0))),
        unfreeze_last_n_blocks=unfreeze_val,
        grad_clip_norm=float(tr.get("grad_clip_norm", 0.5)),
        save_every_n_epochs=max(1, int(tr.get("save_every_n_epochs", 1))),
        keep_top_k_checkpoints=max(1, int(tr.get("keep_top_k_checkpoints", 5))),
        seed=int(tr.get("seed", 42)),
        checkpoint_output_dir=_resolve_project_path(tr["checkpoint_output_dir"]),
    )

    opt = raw["optimizer"]
    optimizer_cfg = FinetuneOptimizerConfig(
        name=str(opt.get("name", "adamw")).lower(),
        head_lr=float(opt["head_lr"]),
        backbone_lr=float(opt["backbone_lr"]),
        weight_decay=float(opt.get("weight_decay", 1e-4)),
        scheduler=str(opt.get("scheduler", "cosine")).lower(),
        min_lr_ratio=float(opt.get("min_lr_ratio", 0.05)),
    )

    ls = raw["loss"]
    loss_cfg = FinetuneLossConfig(
        focal_weight=float(ls.get("focal_weight", 1.0)),
        l1_weight=float(ls.get("l1_weight", 5.0)),
        giou_weight=float(ls.get("giou_weight", 2.0)),
        kd_score_weight=float(ls.get("kd_score_weight", 1.0)),
        kd_box_weight=float(ls.get("kd_box_weight", 1.0)),
        kd_feat_weight=float(ls.get("kd_feat_weight", 0.5)),
        kd_temperature=float(ls.get("kd_temperature", 2.0)),
    )

    return FinetuneS2TConfig(
        paths=paths_cfg,
        logging=logging_cfg,
        log_level=log_level,
        teacher=teacher_cfg,
        student=student_cfg,
        data=data_cfg,
        train=train_cfg,
        optimizer=optimizer_cfg,
        loss=loss_cfg,
    )


def render_prepare_config(cfg: PrepareConfig) -> str:
    root = cfg.paths.project_root
    return "\n".join(
        [
            f"[paths]   data={_rel_display_path(cfg.paths.data_dir, root)} out={_rel_display_path(cfg.paths.output_manifest_dir, root)}",
            f"[sources] train_val={list(cfg.datasets.train_val_sources)} test={list(cfg.datasets.test_sources)} raw={cfg.datasets.raw_subdir}",
            (
                f"[filter]  vis=[{cfg.filter.min_visibility}, {cfg.filter.max_visibility}] "
                f"min_wh=({cfg.filter.min_box_w:g},{cfg.filter.min_box_h:g}) "
                f"min_area={cfg.filter.min_box_area_ratio} min_len={cfg.filter.min_seq_len}"
            ),
            (
                f"[split]   val_ratio={cfg.split.val_split_ratio} seed={cfg.split.seed} | "
                f"buckets=(clean>={cfg.occlusion_buckets.clean_min_vis}, partial>={cfg.occlusion_buckets.partial_min_vis})"
            ),
        ]
    )


def render_finetune_config(cfg: FinetuneS2TConfig) -> str:
    root = cfg.paths.project_root
    t = cfg.train
    o = cfg.optimizer
    ls = cfg.loss
    d = cfg.data
    return "\n".join(
        [
            f"[models]  teacher={cfg.teacher.checkpoint.name}(freeze={cfg.teacher.freeze}) | student={cfg.student.pretrained_backbone.name}(head={cfg.student.head_channels})",
            (
                f"[train]   device={t.device} prec={t.precision} bs={t.batch_size}x{t.grad_accum_steps}={t.effective_batch_size} "
                f"epochs={t.total_epochs}(warmup={t.head_warmup_epochs},unfreeze={t.unfreeze_last_n_blocks}) "
                f"clip={t.grad_clip_norm} topk={t.keep_top_k_checkpoints} out={_rel_display_path(t.checkpoint_output_dir, root)}"
            ),
            f"[optim]   {o.name} head_lr={o.head_lr} bb_lr={o.backbone_lr} wd={o.weight_decay} sched={o.scheduler}(min_r={o.min_lr_ratio})",
            (
                f"[loss]    focal={ls.focal_weight} l1={ls.l1_weight} giou={ls.giou_weight} | "
                f"kd=(score={ls.kd_score_weight}, box={ls.kd_box_weight}, feat={ls.kd_feat_weight}, T={ls.kd_temperature})"
            ),
            (
                f"[data]    samples={d.samples_per_epoch}/{d.val_samples} gap={d.max_frame_gap} "
                f"occ_w={d.occlusion_sample_weight} workers={d.num_workers} "
                f"jitter=(T:{d.template_jitter},S:{d.search_jitter},sc:{d.search_scale_jitter},col:{d.color_jitter},flip:{d.horizontal_flip})"
            ),
        ]
    )
