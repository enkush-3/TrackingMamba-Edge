"""Typed dataclass configuration loader backed by TOML files."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Optional, Sequence, Union

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 fallback
    import tomli as tomllib

from trackingmamba.config.parser import apply_set_overrides

# Wheels bundle TOMLs next to this file. Keep all writable paths in the user's workspace.
_DEFAULTS = Path(__file__).resolve().parent / "defaults"
_CHECKOUT = Path(__file__).resolve().parents[2]
_WORKSPACE = Path.cwd() if _DEFAULTS.is_dir() else _CHECKOUT
PROJECT_ROOT = Path(os.environ.get("TRACKINGMAMBA_ROOT", _WORKSPACE)).expanduser().resolve()


@dataclass(frozen=True)
class PathsConfig:
    """Resolved workspace directory paths."""

    project_root: Path
    checkpoint_dir: Path
    output_dir: Path
    logs_dir: Path
    data_dir: Path
    benchmark_dir: Path = PROJECT_ROOT / "output" / "benchmarks"


@dataclass(frozen=True)
class LoggingConfig:
    """Single-file sequential experiment log settings."""

    enabled: bool = True
    timezone: str = "Asia/Ulaanbaatar"
    log_frames_mode: str = "all"


@dataclass(frozen=True)
class RuntimeConfig:
    """Runtime execution preferences and engineering acceleration toggles."""

    device: str
    precision: str
    use_cuda_graph: bool
    use_z_cache: bool
    use_async_io: bool
    input_color_format: str
    log_level: str


@dataclass(frozen=True)
class BenchmarkConfig:
    """Benchmarking parameters."""

    warmup_frames: int


@dataclass(frozen=True)
class HUDConfig:
    """Live display overlay preferences."""

    enabled: bool


@dataclass(frozen=True)
class MambaSensorConfig:
    """Settings for detecting changes in the Mamba time step (delta_t)."""

    enabled: bool
    ema_alpha: float
    warmup_frames: int
    dt_anomaly_thresh: float


@dataclass(frozen=True)
class AdaptiveSkipConfig:
    """Kalman-guided adaptive frame skipping parameters."""

    enabled: bool
    max_skip: int
    min_stable_frames: int
    skip_score_thresh: float
    max_innovation_ratio: float


@dataclass(frozen=True)
class OcclusionGuardConfig:
    """Occlusion gating, coasting, and progressive search expansion."""

    enabled: bool
    occ_score_thresh: float
    soft_occ_score_thresh: float
    recover_score_thresh: float = 0.62
    velocity_damping: float = 0.90
    max_coast_frames: int = 30
    search_scale_steps: tuple[float, ...] = (4.0, 5.0, 6.0)
    recover_confirm_frames: int = 2
    reset_velocity_on_recover: bool = True


@dataclass(frozen=True)
class ModelConfig:
    """Model architecture and checkpoint settings."""

    name: str
    backbone: str
    stride: int
    head_type: str
    head_channels: int
    drop_path_rate: float
    checkpoint: Path
    embed_dim: Optional[int] = None


@dataclass(frozen=True)
class TrackerConfig:
    """Preprocessing, crop, postprocessing, and tracker system settings."""

    template_size: int
    template_factor: float
    search_size: int
    search_factor: float
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    clip_margin: int
    adaptive_skip: AdaptiveSkipConfig
    occlusion_guard: OcclusionGuardConfig


@dataclass(frozen=True)
class AppConfig:
    """Top-level typed application configuration."""

    paths: PathsConfig
    logging: LoggingConfig
    runtime: RuntimeConfig
    benchmark: BenchmarkConfig
    hud: HUDConfig
    mamba_sensor: MambaSensorConfig
    model: ModelConfig
    tracker: TrackerConfig


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("rb") as f:
        return tomllib.load(f)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def _resolve_config_file(path_like: Union[str, Path]) -> Path:
    path = Path(path_like)
    if path.is_absolute():
        return path.resolve()
    for candidate in (Path.cwd() / path, PROJECT_ROOT / path):
        if candidate.is_file():
            return candidate.resolve()
    if path.parent == Path("configs"):
        bundled = _DEFAULTS / path.name
        if bundled.is_file():
            return bundled
        if not _DEFAULTS.is_dir() and (_CHECKOUT / path).is_file():
            return (_CHECKOUT / path).resolve()
    return (PROJECT_ROOT / path).resolve()


def _resolve_project_path(raw: Union[str, Path], base_dir: Path = PROJECT_ROOT) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path.resolve()
    return (base_dir / path).resolve()


def _resolve_checkpoint_path(raw: Union[str, Path], checkpoint_dir: Path, is_cli_override: bool) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path.resolve()
    if is_cli_override:
        cwd_candidate = Path.cwd() / path
        if cwd_candidate.is_file():
            return cwd_candidate.resolve()
        project_candidate = PROJECT_ROOT / path
        if project_candidate.is_file():
            return project_candidate.resolve()
        return (checkpoint_dir / path).resolve()
    if len(path.parts) == 1:
        return (checkpoint_dir / path).resolve()
    return (PROJECT_ROOT / path).resolve()


def load_config(
    model_config_path: Union[str, Path] = "configs/vim_small.toml",
    base_config_path: Optional[Union[str, Path]] = None,
    checkpoint_override: Optional[Union[str, Path]] = None,
    device_override: Optional[str] = None,
    output_dir_override: Optional[Union[str, Path]] = None,
    warmup_override: Optional[int] = None,
    precision_override: Optional[str] = None,
    use_cuda_graph_override: Optional[bool] = None,
    use_z_cache_override: Optional[bool] = None,
    use_async_io_override: Optional[bool] = None,
    input_color_format_override: Optional[str] = None,
    mamba_sensor_override: Optional[bool] = None,
    adaptive_skip_override: Optional[bool] = None,
    occlusion_guard_override: Optional[bool] = None,
    set_overrides: Optional[Sequence[str]] = None,
) -> AppConfig:
    """Load base + model TOML configs with environment, `--set`, and CLI overrides."""
    base_path = _resolve_config_file(base_config_path or "configs/base.toml")
    model_path = _resolve_config_file(model_config_path)

    raw = _deep_merge(_read_toml(base_path), _read_toml(model_path))
    if set_overrides:
        raw = apply_set_overrides(raw, set_overrides)

    paths_raw = raw["paths"]
    checkpoint_dir_raw = os.environ.get("TRACKINGMAMBA_CHECKPOINT_DIR", paths_raw["checkpoint_dir"])
    output_dir_raw = output_dir_override or os.environ.get("TRACKINGMAMBA_OUTPUT_DIR", paths_raw["output_dir"])
    logs_dir_raw = os.environ.get("TRACKINGMAMBA_LOGS_DIR", paths_raw.get("logs_dir", "logs"))
    benchmark_dir_raw = os.environ.get("TRACKINGMAMBA_BENCHMARK_DIR", paths_raw.get("benchmark_dir", "output/benchmarks"))
    data_dir_raw = os.environ.get("TRACKINGMAMBA_DATA_DIR", paths_raw["data_dir"])

    checkpoint_dir = _resolve_project_path(checkpoint_dir_raw)
    paths_cfg = PathsConfig(
        project_root=PROJECT_ROOT,
        checkpoint_dir=checkpoint_dir,
        output_dir=_resolve_project_path(output_dir_raw),
        logs_dir=_resolve_project_path(logs_dir_raw),
        data_dir=_resolve_project_path(data_dir_raw),
        benchmark_dir=_resolve_project_path(benchmark_dir_raw),
    )

    log_raw = raw.get("logging", {})
    frames_mode = str(log_raw.get("log_frames_mode", "all")).strip().lower()
    if frames_mode not in ("all", "events_only", "none"):
        raise ValueError(
            f"Unsupported logging.log_frames_mode: '{frames_mode}' (expected 'all', 'events_only', or 'none')"
        )
    logging_cfg = LoggingConfig(
        enabled=bool(log_raw.get("enabled", True)),
        timezone=str(log_raw.get("timezone", "Asia/Ulaanbaatar")),
        log_frames_mode=frames_mode,
    )

    rt_raw = raw["runtime"]
    device_val = device_override or os.environ.get("TRACKINGMAMBA_DEVICE", rt_raw["device"])
    precision_val = str(precision_override or rt_raw.get("precision", "auto")).strip().lower()
    if precision_val not in ("auto", "fp32", "fp16", "bf16"):
        raise ValueError(f"Unsupported runtime.precision: '{precision_val}'")
    color_fmt = str(input_color_format_override or rt_raw.get("input_color_format", "bgr")).strip().lower()
    if color_fmt not in ("bgr", "rgb"):
        raise ValueError(f"Unsupported runtime.input_color_format: '{color_fmt}' (expected 'bgr' or 'rgb')")
    runtime_cfg = RuntimeConfig(
        device=str(device_val),
        precision=precision_val,
        use_cuda_graph=bool(rt_raw.get("use_cuda_graph", True) if use_cuda_graph_override is None else use_cuda_graph_override),
        use_z_cache=bool(rt_raw.get("use_z_cache", True) if use_z_cache_override is None else use_z_cache_override),
        use_async_io=bool(rt_raw.get("use_async_io", True) if use_async_io_override is None else use_async_io_override),
        input_color_format=color_fmt,
        log_level=str(rt_raw.get("log_level", "INFO")).upper(),
    )

    bench_raw = raw["benchmark"]
    warmup_val = int(warmup_override if warmup_override is not None else bench_raw["warmup_frames"])
    benchmark_cfg = BenchmarkConfig(warmup_frames=max(0, warmup_val))
    hud_cfg = HUDConfig(enabled=bool(raw["hud"]["enabled"]))

    sensor_raw = raw.get("mamba_sensor", {})
    sensor_cfg = MambaSensorConfig(
        enabled=bool(sensor_raw.get("enabled", True) if mamba_sensor_override is None else mamba_sensor_override),
        ema_alpha=float(sensor_raw.get("ema_alpha", 0.05)),
        warmup_frames=max(1, int(sensor_raw.get("warmup_frames", 10))),
        dt_anomaly_thresh=float(sensor_raw.get("dt_anomaly_thresh", 2.5)),
    )

    model_raw = raw["model"]
    ckpt_raw = checkpoint_override if checkpoint_override is not None else model_raw["checkpoint"]
    checkpoint_path = _resolve_checkpoint_path(ckpt_raw, checkpoint_dir, is_cli_override=checkpoint_override is not None)
    model_cfg = ModelConfig(
        name=str(model_raw["name"]),
        backbone=str(model_raw["backbone"]),
        stride=int(model_raw["stride"]),
        head_type=str(model_raw["head_type"]),
        head_channels=int(model_raw["head_channels"]),
        drop_path_rate=float(model_raw["drop_path_rate"]),
        checkpoint=checkpoint_path,
        embed_dim=int(model_raw["embed_dim"]) if model_raw.get("embed_dim") is not None else None,
    )

    tracker_raw = raw["tracker"]
    mean_vals = tuple(float(v) for v in tracker_raw["mean"])
    std_vals = tuple(float(v) for v in tracker_raw["std"])
    if len(mean_vals) != 3 or len(std_vals) != 3:
        raise ValueError("tracker.mean and tracker.std must each have exactly 3 float values.")

    skip_raw = tracker_raw.get("adaptive_skip", {})
    skip_cfg = AdaptiveSkipConfig(
        enabled=bool(skip_raw.get("enabled", True) if adaptive_skip_override is None else adaptive_skip_override),
        max_skip=max(0, int(skip_raw.get("max_skip", 1))),
        min_stable_frames=max(0, int(skip_raw.get("min_stable_frames", 5))),
        skip_score_thresh=float(skip_raw.get("skip_score_thresh", 0.72)),
        max_innovation_ratio=float(skip_raw.get("max_innovation_ratio", 0.15)),
    )

    guard_raw = tracker_raw.get("occlusion_guard", {})
    raw_steps = tuple(float(v) for v in guard_raw.get("search_scale_steps", [4.0, 5.0, 6.0]))
    if len(raw_steps) < 3:
        raise ValueError("tracker.occlusion_guard.search_scale_steps must have at least 3 float entries.")
    guard_cfg = OcclusionGuardConfig(
        enabled=bool(guard_raw.get("enabled", True) if occlusion_guard_override is None else occlusion_guard_override),
        occ_score_thresh=float(guard_raw.get("occ_score_thresh", 0.45)),
        soft_occ_score_thresh=float(guard_raw.get("soft_occ_score_thresh", 0.60)),
        recover_score_thresh=float(guard_raw.get("recover_score_thresh", 0.62)),
        velocity_damping=float(guard_raw.get("velocity_damping", 0.90)),
        max_coast_frames=max(1, int(guard_raw.get("max_coast_frames", 30))),
        search_scale_steps=raw_steps,
        recover_confirm_frames=max(1, int(guard_raw.get("recover_confirm_frames", 2))),
        reset_velocity_on_recover=bool(guard_raw.get("reset_velocity_on_recover", True)),
    )

    tracker_cfg = TrackerConfig(
        template_size=int(tracker_raw["template_size"]),
        template_factor=float(tracker_raw["template_factor"]),
        search_size=int(tracker_raw["search_size"]),
        search_factor=float(tracker_raw["search_factor"]),
        mean=(mean_vals[0], mean_vals[1], mean_vals[2]),
        std=(std_vals[0], std_vals[1], std_vals[2]),
        clip_margin=int(tracker_raw["clip_margin"]),
        adaptive_skip=skip_cfg,
        occlusion_guard=guard_cfg,
    )

    return AppConfig(
        paths=paths_cfg,
        logging=logging_cfg,
        runtime=runtime_cfg,
        benchmark=benchmark_cfg,
        hud=hud_cfg,
        mamba_sensor=sensor_cfg,
        model=model_cfg,
        tracker=tracker_cfg,
    )


def _rel_display_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return os.path.relpath(path, root)


def _toml_bool(val: bool) -> str:
    return "true" if val else "false"


def _toml_float_list(vals: tuple[float, ...]) -> str:
    return "[" + ", ".join(f"{v:g}" if v.is_integer() else f"{v}" for v in vals) + "]"


def render_config_toml(config: AppConfig) -> str:
    """Serialize the active resolved AppConfig into clean TOML text."""
    root = config.paths.project_root
    ckpt_display = (
        config.model.checkpoint.name
        if config.model.checkpoint.parent == config.paths.checkpoint_dir
        else _rel_display_path(config.model.checkpoint, root)
    )
    steps_str = "[" + ", ".join(f"{v:.1f}" for v in config.tracker.occlusion_guard.search_scale_steps) + "]"
    lines = [
        "[paths]",
        f'checkpoint_dir = "{_rel_display_path(config.paths.checkpoint_dir, root)}"',
        f'output_dir = "{_rel_display_path(config.paths.output_dir, root)}"',
        f'logs_dir = "{_rel_display_path(config.paths.logs_dir, root)}"',
        f'data_dir = "{_rel_display_path(config.paths.data_dir, root)}"',
        "",
        "[logging]",
        f"enabled = {_toml_bool(config.logging.enabled)}",
        f'timezone = "{config.logging.timezone}"',
        "",
        "[runtime]",
        f'device = "{config.runtime.device}"',
        f'precision = "{config.runtime.precision}"',
        f"use_cuda_graph = {_toml_bool(config.runtime.use_cuda_graph)}",
        f"use_z_cache = {_toml_bool(config.runtime.use_z_cache)}",
        f"use_async_io = {_toml_bool(config.runtime.use_async_io)}",
        f'input_color_format = "{config.runtime.input_color_format}"',
        f'log_level = "{config.runtime.log_level}"',
        "",
        "[benchmark]",
        f"warmup_frames = {config.benchmark.warmup_frames}",
        "",
        "[hud]",
        f"enabled = {_toml_bool(config.hud.enabled)}",
        "",
        "[mamba_sensor]",
        f"enabled = {_toml_bool(config.mamba_sensor.enabled)}",
        f"ema_alpha = {config.mamba_sensor.ema_alpha}",
        f"warmup_frames = {config.mamba_sensor.warmup_frames}",
        f"dt_anomaly_thresh = {config.mamba_sensor.dt_anomaly_thresh}",
        "",
        "[model]",
        f'name = "{config.model.name}"',
        f'backbone = "{config.model.backbone}"',
        f"stride = {config.model.stride}",
        f'head_type = "{config.model.head_type}"',
        f"head_channels = {config.model.head_channels}",
        f"drop_path_rate = {config.model.drop_path_rate}",
        f'checkpoint = "{ckpt_display}"',
        "",
        "[tracker]",
        f"template_size = {config.tracker.template_size}",
        f"template_factor = {config.tracker.template_factor}",
        f"search_size = {config.tracker.search_size}",
        f"search_factor = {config.tracker.search_factor}",
        f"mean = {_toml_float_list(config.tracker.mean)}",
        f"std = {_toml_float_list(config.tracker.std)}",
        f"clip_margin = {config.tracker.clip_margin}",
        "",
        "[tracker.adaptive_skip]",
        f"enabled = {_toml_bool(config.tracker.adaptive_skip.enabled)}",
        f"max_skip = {config.tracker.adaptive_skip.max_skip}",
        f"min_stable_frames = {config.tracker.adaptive_skip.min_stable_frames}",
        f"skip_score_thresh = {config.tracker.adaptive_skip.skip_score_thresh}",
        f"max_innovation_ratio = {config.tracker.adaptive_skip.max_innovation_ratio}",
        "",
        "[tracker.occlusion_guard]",
        f"enabled = {_toml_bool(config.tracker.occlusion_guard.enabled)}",
        f"occ_score_thresh = {config.tracker.occlusion_guard.occ_score_thresh}",
        f"soft_occ_score_thresh = {config.tracker.occlusion_guard.soft_occ_score_thresh}",
        f"recover_score_thresh = {config.tracker.occlusion_guard.recover_score_thresh}",
        f"recover_confirm_frames = {config.tracker.occlusion_guard.recover_confirm_frames}",
        f"reset_velocity_on_recover = {_toml_bool(config.tracker.occlusion_guard.reset_velocity_on_recover)}",
        f"velocity_damping = {config.tracker.occlusion_guard.velocity_damping}",
        f"max_coast_frames = {config.tracker.occlusion_guard.max_coast_frames}",
        f"search_scale_steps = {steps_str}",
    ]
    return "\n".join(lines)


def render_compact_config(config: AppConfig) -> str:
    """Serialize active resolved AppConfig into a 4-line compact grouped summary."""
    rt = config.runtime
    m = config.model
    tr = config.tracker
    s = config.mamba_sensor
    sk = tr.adaptive_skip
    g = tr.occlusion_guard

    s_tag = "on" if s.enabled else "off"
    sk_tag = "on" if sk.enabled else "off"
    g_tag = "on" if g.enabled else "off"
    scales_str = "[" + ",".join(f"{v:.1f}" for v in g.search_scale_steps) + "]"

    return "\n".join(
        [
            (
                f"[runtime] device={rt.device} precision={rt.precision} "
                f"cuda_graph={_toml_bool(rt.use_cuda_graph)} z_cache={_toml_bool(rt.use_z_cache)} "
                f"async_io={_toml_bool(rt.use_async_io)} color={rt.input_color_format}"
            ),
            (
                f"[model]   name={m.name} backbone={m.backbone} stride={m.stride} "
                f"head={m.head_type}({m.head_channels}) ckpt={m.checkpoint.name}"
            ),
            (
                f"[tracker] T={tr.template_size}({tr.template_factor:g}x) "
                f"S={tr.search_size}({tr.search_factor:g}x) clip={tr.clip_margin} | "
                f"sensor=({s_tag}, a={s.ema_alpha}, w={s.warmup_frames}, th={s.dt_anomaly_thresh}) | "
                f"skip=({sk_tag}, max={sk.max_skip}, min_st={sk.min_stable_frames}, "
                f"scr={sk.skip_score_thresh}, inn={sk.max_innovation_ratio})"
            ),
            (
                f"[guard]   {g_tag}, occ={g.occ_score_thresh}, soft={g.soft_occ_score_thresh}, "
                f"rec={g.recover_score_thresh}, confirm={g.recover_confirm_frames}, "
                f"rst_vel={_toml_bool(g.reset_velocity_on_recover)}, damp={g.velocity_damping}, "
                f"coast={g.max_coast_frames}, scales={scales_str}"
            ),
        ]
    )
