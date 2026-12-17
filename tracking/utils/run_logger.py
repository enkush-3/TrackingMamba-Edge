"""Single-file sequential experiment logger writing compact logs/<stage>/YYYY-MM/DD/run-<N>.log."""

from datetime import datetime
import json
import logging
import os
from pathlib import Path
import platform
import re
import subprocess
from typing import Any, Literal, Mapping, Optional, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import torch

from trackingmamba.config.loader import AppConfig, render_compact_config
from trackingmamba.exp.acceleration.precision import RuntimePolicy
from trackingmamba.utils.labels import format_state_counts, state_label

LogStage = Literal["prepare", "finetune", "track"]
LogFramesMode = Literal["all", "events_only", "none"]
VALID_LOG_STAGES: tuple[str, ...] = ("prepare", "finetune", "track")
VALID_LOG_FRAMES_MODES: tuple[str, ...] = ("all", "events_only", "none")

_OCCLUSION_STATES = frozenset({"OCCLUDED", "RE-DETECT"})
_RUN_FILE_RE = re.compile(r"^run-([1-9][0-9]*)\.log$")
_COMPACT_FRAME_HEADERS: tuple[str, ...] = (
    "f",
    "tot",
    "pre",
    "gpu",
    "post",
    "io",
    "scr",
    "state",
    "dt_z",
    "scl",
    "bbox [x,y,w,h]",
)
_RIGHT_ALIGN_COLS = {"f", "tot", "pre", "gpu", "post", "io", "scr", "dt_z", "scl"}


def _get_tz(tz_name: str):
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, KeyError, ValueError):
        return datetime.now().astimezone().tzinfo


class _TZFormatter(logging.Formatter):
    """Logging formatter emitting timestamps in the configured timezone."""

    def __init__(self, tz) -> None:
        super().__init__(
            fmt="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        self._tz = tz

    def formatTime(self, record: logging.LogRecord, datefmt: Optional[str] = None) -> str:
        dt = datetime.fromtimestamp(record.created, tz=self._tz)
        return dt.strftime(datefmt or "%Y-%m-%d %H:%M:%S")


def _git_info(repo_dir: Path) -> str:
    def _run(args: list[str]) -> str:
        return (
            subprocess.check_output(args, cwd=str(repo_dir), stderr=subprocess.DEVNULL, timeout=2.0)
            .decode("utf-8")
            .strip()
        )

    try:
        branch = _run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
        commit = _run(["git", "rev-parse", "--short", "HEAD"])
        return f"{branch}@{commit}" if branch and commit else "N/A"
    except Exception:
        return "N/A"


def format_markdown_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    right_align: Optional[set[str]] = None,
) -> str:
    """Render a compact, column-aligned Markdown/ASCII table."""
    align_right = right_align or set()
    widths = [max(2, len(h)) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            if len(cell) > widths[i]:
                widths[i] = len(cell)

    def _fmt_cell(col_name: str, text: str, width: int) -> str:
        return text.rjust(width) if col_name in align_right else text.ljust(width)

    header_line = "| " + " | ".join(_fmt_cell(h, h, widths[i]) for i, h in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("-" * max(2, w) for w in widths) + " |"
    lines = [header_line, sep_line]
    for row in rows:
        lines.append("| " + " | ".join(_fmt_cell(headers[i], row[i], widths[i]) for i in range(len(headers))) + " |")
    return "\n".join(lines)


def _rel_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return os.path.relpath(path, root)


def _round_json_obj(obj: Any) -> Any:
    if isinstance(obj, float):
        return round(obj, 4)
    if isinstance(obj, dict):
        return {k: _round_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_json_obj(v) for v in obj]
    return obj


def _format_states(state_counts: Mapping[str, int]) -> str:
    if not state_counts:
        return "none"
    return format_state_counts(state_counts)


def format_env_summary(project_root: Path) -> str:
    """Return compact environment summary string (OS, Python, PyTorch, CUDA, cuDNN, git)."""
    os_short = f"{platform.system()} {platform.machine()}"
    cuda_ver = torch.version.cuda or "N/A"
    cudnn_ver = torch.backends.cudnn.version()
    git_ref = _git_info(project_root)
    return (
        f"{os_short} | Py {platform.python_version()} | Torch {torch.__version__} | "
        f"CUDA {cuda_ver} | cuDNN {cudnn_ver if cudnn_ver is not None else 'N/A'} | git {git_ref}"
    )


def format_gpu_summary(policy: RuntimePolicy, device: torch.device) -> str:
    """Return compact GPU & runtime policy summary line."""
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        total_vram_mb = torch.cuda.get_device_properties(idx).total_memory / (1024.0 * 1024.0)
        cap_str = f"sm_{policy.capability[0]}{policy.capability[1]}" if policy.capability else "N/A"
    else:
        total_vram_mb = 0.0
        cap_str = "N/A"
    return (
        f"{policy.gpu_name} ({cap_str}, {total_vram_mb:.0f} MB, TC={policy.has_tensor_cores}) | "
        f"{policy.precision_label} | cudnn.bench={policy.cudnn_benchmark}"
    )


def format_occlusion_events(frame_rows: Sequence[Mapping[str, Any]]) -> str:
    """Group consecutive OCCLUDED / RE-DETECT frames into an aligned occlusion timeline."""
    if not frame_rows:
        return "(none)"

    has_preset = "preset" in frame_rows[0]
    groups: list[tuple[Optional[str], list[Mapping[str, Any]]]] = []
    if has_preset:
        by_preset: dict[str, list[Mapping[str, Any]]] = {}
        order: list[str] = []
        for row in frame_rows:
            pname = str(row.get("preset", ""))
            if pname not in by_preset:
                by_preset[pname] = []
                order.append(pname)
            by_preset[pname].append(row)
        for pname in order:
            groups.append((pname, by_preset[pname]))
    else:
        groups.append((None, list(frame_rows)))

    episodes: list[tuple[str, str, str, str, float, float, str]] = []
    ep_idx = 0

    for preset_name, rows in groups:
        i = 0
        n = len(rows)
        while i < n:
            if str(rows[i].get("state", "")) not in _OCCLUSION_STATES:
                i += 1
                continue

            j = i
            while j < n and str(rows[j].get("state", "")) in _OCCLUSION_STATES:
                j += 1

            ep_rows = rows[i:j]
            ep_idx += 1
            start_f = int(ep_rows[0].get("frame_id", 0))
            end_f = int(ep_rows[-1].get("frame_id", 0))
            span_str = f"f={start_f}..{end_f}" if start_f != end_f else f"f={start_f}"
            dur_str = f"({len(ep_rows)}f)"

            # Collapse consecutive states into OCC(nf) -> RE-DET(mf)
            phase_parts: list[str] = []
            curr_st: Optional[str] = None
            curr_cnt = 0
            for r in ep_rows:
                st = str(r.get("state", ""))
                short = "OCC" if st == "OCCLUDED" else "RE-DET"
                if short == curr_st:
                    curr_cnt += 1
                else:
                    if curr_st is not None:
                        phase_parts.append(f"{curr_st}({curr_cnt}f)")
                    curr_st = short
                    curr_cnt = 1
            if curr_st is not None:
                phase_parts.append(f"{curr_st}({curr_cnt}f)")
            phase_str = " -> ".join(phase_parts)

            max_dt_z = max(float(r.get("dt_z", 0.0)) for r in ep_rows)
            max_scl = max(float(r.get("search_scale", 0.0)) for r in ep_rows)

            if j < n:
                rec_f = int(rows[j].get("frame_id", 0))
                rec_scr = float(rows[j].get("score", 0.0))
                rec_str = f"-> rec f={rec_f} (scr={rec_scr:.3f})"
            else:
                rec_str = f"-> unrecovered (end f={end_f})"

            tag = f"#{ep_idx}" if preset_name is None else f"#{ep_idx} [{preset_name}]"
            episodes.append((tag, span_str, dur_str, phase_str, max_dt_z, max_scl, rec_str))
            i = j

    if not episodes:
        return "(none)"

    w_tag = max(len(e[0]) for e in episodes)
    w_span = max(len(e[1]) for e in episodes)
    w_dur = max(len(e[2]) for e in episodes)
    w_phase = max(len(e[3]) for e in episodes)

    lines = [
        (
            f"{tag:<{w_tag}}  {span:<{w_span}}  {dur:<{w_dur}}  {phase:<{w_phase}}  "
            f"| max_dt_z={dt_z:.2f} | max_scl={scl:.1f}x {rec}"
        )
        for tag, span, dur, phase, dt_z, scl, rec in episodes
    ]
    return "\n".join(lines)


def _select_events_only_rows(
    frame_rows: Sequence[Mapping[str, Any]],
    context_frames: int = 2,
) -> list[Optional[Mapping[str, Any]]]:
    """Select OCCLUDED/RE-DETECT rows plus +-context_frames, inserting None separators between gaps."""
    if not frame_rows:
        return []

    has_preset = "preset" in frame_rows[0]
    n = len(frame_rows)
    selected: set[int] = set()

    for i, row in enumerate(frame_rows):
        if str(row.get("state", "")) in _OCCLUSION_STATES:
            preset_i = row.get("preset") if has_preset else None
            lo = max(0, i - context_frames)
            hi = min(n - 1, i + context_frames)
            for k in range(lo, hi + 1):
                if not has_preset or frame_rows[k].get("preset") == preset_i:
                    selected.add(k)

    if not selected:
        return []

    out: list[Optional[Mapping[str, Any]]] = []
    prev_idx: Optional[int] = None
    for idx in sorted(selected):
        if prev_idx is not None and idx > prev_idx + 1:
            out.append(None)  # Visual gap separator
        out.append(frame_rows[idx])
        prev_idx = idx
    return out


def _build_compact_summary_lines(summary_dict: Mapping[str, Any]) -> list[str]:
    """Build compact human-readable summary lines plus 1-line JSON for either single-run or ablation."""
    if "presets" in summary_dict and isinstance(summary_dict["presets"], Mapping):
        headers = [
            "Preset",
            "Prec",
            "CG",
            "E2E FPS",
            "Infer FPS",
            "GPU ms",
            "P95 ms",
            "VRAM MB",
            "Skip %",
            "AvgScr",
            "States",
        ]
        rows: list[list[str]] = []
        for name, p in summary_dict["presets"].items():
            rows.append(
                [
                    str(name),
                    str(p.get("precision", "")),
                    "ON" if p.get("cuda_graph") else "OFF",
                    f"{float(p.get('e2e_fps', 0.0)):.1f}",
                    f"{float(p.get('pure_infer_fps', 0.0)):.1f}",
                    f"{float(p.get('avg_gpu_ms', 0.0)):.1f}",
                    f"{float(p.get('p95_latency_ms', 0.0)):.1f}",
                    f"{float(p.get('peak_vram_mb', 0.0)):.0f}",
                    f"{float(p.get('skip_pct', 0.0)):.1f}",
                    f"{float(p.get('avg_score', 0.0)):.2f}",
                    _format_states(p.get("state_counts", {})),
                ]
            )
        lines = []
        if rows:
            lines.append(
                format_markdown_table(
                    headers,
                    rows,
                    right_align={"E2E FPS", "Infer FPS", "GPU ms", "P95 ms", "VRAM MB", "Skip %", "AvgScr"},
                )
            )
        diff = summary_dict.get("optimized_vs_baseline_max_bbox_diff_px")
        passed = summary_dict.get("optimized_vs_baseline_parity_pass")
        if diff is not None:
            lines.append(f"Parity     : Optimized vs baseline [{'PASS' if passed else 'FAIL'}] max_bbox_diff={diff:.8e} px")
        lines.append("JSON       : " + json.dumps(_round_json_obj(dict(summary_dict)), separators=(", ", ": ")))
        return lines

    # Single-run tracking summary (trackingmamba.tracker.video)
    measured = int(summary_dict.get("measured_frames", 0))
    if measured == 0:
        return [
            f"Frames     : 0 | States: {_format_states(summary_dict.get('state_counts', {}))}",
            "JSON       : " + json.dumps(_round_json_obj(dict(summary_dict)), separators=(", ", ": ")),
        ]

    cg_str = "ON" if summary_dict.get("cuda_graph") else "OFF"
    return [
        (
            f"Model      : {summary_dict.get('model_name')} ({float(summary_dict.get('params_m', 0.0)):.2f}M) | "
            f"{summary_dict.get('precision')} | {summary_dict.get('gpu_name')} | CUDA Graph: {cg_str}"
        ),
        (
            f"Frames     : {measured} (warmup: {int(summary_dict.get('warmup_skipped', 0))}) | "
            f"States: {_format_states(summary_dict.get('state_counts', {}))}"
        ),
        (
            f"FPS / Lat  : E2E={float(summary_dict.get('e2e_fps', 0.0)):.1f} FPS "
            f"({float(summary_dict.get('avg_total_ms', 0.0)):.1f} ms) | "
            f"Infer={float(summary_dict.get('pure_infer_fps', 0.0)):.1f} FPS "
            f"(GPU(infer): {float(summary_dict.get('avg_gpu_ms', 0.0)):.1f} | "
            f"Pre: {float(summary_dict.get('avg_pre_ms', 0.0)):.1f} | "
            f"Post: {float(summary_dict.get('avg_post_ms', 0.0)):.1f} | "
            f"IO: {float(summary_dict.get('avg_io_ms', 0.0)):.1f}) | "
            f"P95={float(summary_dict.get('p95_latency_ms', 0.0)):.1f} ms"
        ),
        (
            f"VRAM / Trk : Peak={float(summary_dict.get('peak_vram_mb', 0.0)):.0f} MB | "
            f"Score avg={float(summary_dict.get('avg_score', 0.0)):.2f} "
            f"min={float(summary_dict.get('min_score', 0.0)):.2f} | "
            f"Skip={float(summary_dict.get('skip_pct', 0.0)):.1f}% | "
            f"Avg dt_z={float(summary_dict.get('avg_dt_z', 0.0)):.2f}"
        ),
        "JSON       : " + json.dumps(_round_json_obj(dict(summary_dict)), separators=(", ", ": ")),
    ]


class RunLogger:
    """Compact stage-separated single-file logger: Header -> Config -> Runtime Log -> Summary -> Events -> Table."""

    def __init__(
        self,
        logs_dir: Path,
        stage: LogStage = "track",
        timezone: str = "Asia/Ulaanbaatar",
        enabled: bool = True,
        log_level: str = "INFO",
        log_frames_mode: LogFramesMode = "all",
    ) -> None:
        if stage not in VALID_LOG_STAGES:
            raise ValueError(f"Unsupported log stage '{stage}'. Expected one of {VALID_LOG_STAGES}.")
        normalized_mode = str(log_frames_mode).strip().lower()
        if normalized_mode not in VALID_LOG_FRAMES_MODES:
            raise ValueError(
                f"Unsupported log_frames_mode '{log_frames_mode}'. Expected one of {VALID_LOG_FRAMES_MODES}."
            )

        self.logs_dir = logs_dir
        self.stage: LogStage = stage
        self.timezone_name = timezone
        self._tz = _get_tz(timezone)
        self.enabled = enabled
        self.log_level = getattr(logging, log_level.upper(), logging.INFO)
        self.log_frames_mode: str = normalized_mode

        self.start_time: datetime = datetime.now(self._tz)
        self.run_id: Optional[str] = None
        self.log_path: Optional[Path] = None
        self._file_handler: Optional[logging.FileHandler] = None
        self._finalized: bool = False

        if self.enabled:
            self.run_id, self.log_path = self._allocate_run_file()

    def _allocate_run_file(self) -> tuple[str, Path]:
        """Atomically create the next 1-indexed logs/<stage>/YYYY-MM/DD/run-<N>.log file."""
        day_dir = (
            self.logs_dir
            / self.stage
            / self.start_time.strftime("%Y-%m")
            / self.start_time.strftime("%d")
        )
        day_dir.mkdir(parents=True, exist_ok=True)

        max_n = 0
        for entry in day_dir.iterdir():
            if entry.is_file():
                match = _RUN_FILE_RE.match(entry.name)
                if match:
                    max_n = max(max_n, int(match.group(1)))

        candidate = max_n + 1
        while True:
            run_id = f"run-{candidate}"
            path = day_dir / f"{run_id}.log"
            try:
                with path.open("x", encoding="utf-8"):
                    pass
                return run_id, path
            except FileExistsError:
                candidate += 1

    def formatted_timestamp(self) -> str:
        return self.start_time.strftime("%Y-%m-%d %H:%M:%S %z") + f" ({self.timezone_name})"

    def display_path(self, project_root: Path) -> Optional[str]:
        if self.log_path is None:
            return None
        return _rel_path(self.log_path, project_root)

    def write_stage_header(self, header_lines: Sequence[str], config_block: str) -> None:
        """Write compact Header + Config sections for any stage, then attach live FileHandler."""
        if not self.enabled or self.log_path is None or self.run_id is None:
            return

        lines = [
            f"==================== RUN HEADER ({self.stage} / {self.run_id}) ====================",
            *header_lines,
            "============================================================",
            "",
            "==================== CONFIG (COMPACT) ====================",
            config_block,
            "==========================================================",
            "",
            "==================== RUNTIME LOG ====================",
        ]
        with self.log_path.open("w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        self._attach_file_handler()

    def write_header(
        self,
        config: AppConfig,
        policy: RuntimePolicy,
        device: torch.device,
        num_params: int,
        script_name: str,
        video_path: Path,
        init_bbox: Optional[Sequence[float]],
        max_frames: Optional[int],
        warmup_frames: int,
    ) -> None:
        """Write deduplicated tracking RUN HEADER + 4-line CONFIG (COMPACT), then attach FileHandler."""
        if not self.enabled or self.log_path is None or self.run_id is None:
            return

        root = config.paths.project_root
        ckpt_path = config.model.checkpoint
        ckpt_size_mb = (ckpt_path.stat().st_size / (1024.0 * 1024.0)) if ckpt_path.is_file() else 0.0
        bbox_str = (
            "[" + ",".join(f"{float(v):.0f}" for v in init_bbox) + "]"
            if init_bbox is not None
            else "interactive ROI"
        )

        header_lines = [
            f"Run     : {self.stage}/{self.run_id} | {self.formatted_timestamp()} | {script_name}",
            f"Env     : {format_env_summary(root)}",
            f"GPU     : {format_gpu_summary(policy, device)}",
            (
                f"Model   : {config.model.name} ({num_params / 1e6:.2f}M) | "
                f"{ckpt_path.name} ({ckpt_size_mb:.1f} MB) | "
                f"T:{config.tracker.template_size}({config.tracker.template_factor:g}x) "
                f"S:{config.tracker.search_size}({config.tracker.search_factor:g}x)"
            ),
            (
                f"Input   : {_rel_path(video_path, root)} | bbox={bbox_str} | "
                f"frames={max_frames if max_frames is not None else 'all'} | warmup={warmup_frames}"
            ),
        ]
        self.write_stage_header(header_lines, render_compact_config(config))

    def _attach_file_handler(self) -> None:
        if self.log_path is None or self._file_handler is not None:
            return
        handler = logging.FileHandler(str(self.log_path), mode="a", encoding="utf-8")
        handler.setLevel(self.log_level)
        handler.setFormatter(_TZFormatter(self._tz))
        logging.getLogger().addHandler(handler)
        self._file_handler = handler

    def _detach_file_handler(self) -> None:
        if self._file_handler is None:
            return
        root_logger = logging.getLogger()
        root_logger.removeHandler(self._file_handler)
        try:
            self._file_handler.flush()
        finally:
            self._file_handler.close()
            self._file_handler = None

    @staticmethod
    def _format_frames_table(frame_rows: Sequence[Optional[Mapping[str, Any]]]) -> str:
        non_empty = [r for r in frame_rows if r is not None]
        if not non_empty:
            return "(no frames recorded)"
        has_preset = "preset" in non_empty[0]
        headers = (("preset",) if has_preset else ()) + _COMPACT_FRAME_HEADERS

        table_rows: list[list[str]] = []
        for row in frame_rows:
            if row is None:
                table_rows.append(["..."] * len(headers))
                continue
            bbox_str = (
                f"{float(row.get('x', 0.0)):.0f}, {float(row.get('y', 0.0)):.0f}, "
                f"{float(row.get('w', 0.0)):.0f}, {float(row.get('h', 0.0)):.0f}"
            )
            cells = [
                str(int(row.get("frame_id", 0))),
                f"{float(row.get('total_ms', 0.0)):.1f}",
                f"{float(row.get('pre_ms', 0.0)):.1f}",
                f"{float(row.get('gpu_ms', 0.0)):.1f}",
                f"{float(row.get('post_ms', 0.0)):.1f}",
                f"{float(row.get('io_ms', 0.0)):.1f}",
                f"{float(row.get('score', 0.0)):.3f}",
                state_label(str(row.get("state", ""))),
                f"{float(row.get('dt_z', 0.0)):.2f}",
                f"{float(row.get('search_scale', 0.0)):.1f}",
                bbox_str,
            ]
            if has_preset:
                cells = [str(row.get("preset", ""))] + cells
            table_rows.append(cells)

        return format_markdown_table(headers, table_rows, right_align=_RIGHT_ALIGN_COLS)

    def finalize(
        self,
        summary_dict: Mapping[str, Any],
        frame_rows: Optional[Sequence[Mapping[str, Any]]] = None,
        cfg_toml_str: Optional[str] = None,
        summary_lines: Optional[Sequence[str]] = None,
        table_title: str = "FRAMES (COMPACT TABLE)",
        table_headers: Optional[Sequence[str]] = None,
        table_rows: Optional[Sequence[Sequence[str]]] = None,
        table_right_align: Optional[set[str]] = None,
        extra_tables: Optional[
            Sequence[tuple[str, Sequence[str], Sequence[Sequence[str]], Optional[set[str]]]]
        ] = None,
    ) -> Optional[Path]:
        """Close live log handler and append SUMMARY, optional EVENTS timeline, and stage table(s)."""
        del cfg_toml_str  # Config is already written up front before RUNTIME LOG.
        if not self.enabled or self.log_path is None or self._finalized:
            return self.log_path
        self._finalized = True
        self._detach_file_handler()

        if summary_lines is not None:
            resolved_summary = list(summary_lines)
            resolved_summary.append(
                "JSON       : " + json.dumps(_round_json_obj(dict(summary_dict)), separators=(", ", ": "))
            )
            summary_block = "\n".join(resolved_summary)
        else:
            summary_block = "\n".join(_build_compact_summary_lines(summary_dict))

        sections = [
            "=====================================================\n\n",
            "==================== SUMMARY ====================\n",
            summary_block + "\n",
            "=================================================\n",
        ]

        if table_headers is not None and table_rows is not None:
            body = (
                format_markdown_table(table_headers, table_rows, right_align=table_right_align)
                if table_rows
                else "(no rows recorded)"
            )
            sections.extend(
                [
                    f"\n==================== {table_title} ====================\n",
                    body + "\n",
                    "================================================================\n",
                ]
            )
        elif frame_rows is not None:
            # Always append concise occlusion timeline right after SUMMARY for tracking runs
            events_block = format_occlusion_events(frame_rows)
            sections.extend(
                [
                    "\n==================== EVENTS (OCCLUSION TIMELINE) ====================\n",
                    events_block + "\n",
                    "=====================================================================\n",
                ]
            )

            if self.log_frames_mode == "all":
                sections.extend(
                    [
                        f"\n==================== {table_title} ====================\n",
                        self._format_frames_table(frame_rows) + "\n",
                        "================================================================\n",
                    ]
                )
            elif self.log_frames_mode == "events_only":
                filtered = _select_events_only_rows(frame_rows, context_frames=2)
                body = self._format_frames_table(filtered) if filtered else "(no occlusion events recorded)"
                sections.extend(
                    [
                        "\n==================== FRAMES (EVENTS ONLY, +-2 CTX) ====================\n",
                        body + "\n",
                        "=======================================================================\n",
                    ]
                )
            # When log_frames_mode == "none", omit the frame table completely.

        if extra_tables:
            for extra_title, headers, rows, right_align in extra_tables:
                body = format_markdown_table(headers, rows, right_align=right_align) if rows else "(no rows recorded)"
                sections.extend(
                    [
                        f"\n==================== {extra_title} ====================\n",
                        body + "\n",
                        "================================================================\n",
                    ]
                )

        with self.log_path.open("a", encoding="utf-8") as f:
            f.writelines(sections)
            f.flush()

        return self.log_path
