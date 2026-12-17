"""Robust unified parser for track/finetune run-<N>.log files and structured benchmark JSONs."""

import json
import logging
from pathlib import Path
import re
from typing import Any, Optional

import pandas as pd

from trackingmamba.utils.labels import KALMAN_SKIP_LABEL

logger = logging.getLogger(__name__)

_HEADER_RUN_RE = re.compile(r"^Run\s*:\s*([^|]+)\|([^|]+)\|(.+)$")
_HEADER_ENV_RE = re.compile(r"^Env\s*:\s*(.+)$")
_HEADER_GPU_RE = re.compile(r"^GPU\s*:\s*(.+)$")
_HEADER_MODEL_RE = re.compile(r"^Model\s*:\s*([^(]+)\(([\d.]+)M\)\s*\|\s*([^\s(]+)")
_HEADER_INPUT_RE = re.compile(r"^Input\s*:\s*([^|]+)\|")
_HEADER_DATA_RE = re.compile(r"^Data\s*:\s*train=(\d+)\s+pairs.*val=(\d+)\s+pairs.*smoke_test=(True|False)")
_HEADER_OUTPUT_RE = re.compile(r"^Output\s*:\s*run\s*#(\d+)")
_EVENT_LINE_RE = re.compile(
    r"^#(\d+)(?:\s+\[([^\]]+)\])?\s+f=(\d+)(?:\.\.(\d+))?\s+\((\d+)f\)\s+(.+?)\s+\|\s+max_dt_z=([\d.]+)\s+\|\s+max_scl=([\d.]+)x\s+->\s+(.+)$"
)


def _split_sections(text: str) -> dict[str, list[str]]:
    """Split a single-file run-<N>.log into named sections."""
    sections: dict[str, list[str]] = {}
    current_key: Optional[str] = None
    header_pat = re.compile(r"^={5,}\s+([A-Z0-9 ()_/+,-]+?)\s+={5,}$")
    close_pat = re.compile(r"^={10,}$")

    for line in text.splitlines():
        m = header_pat.match(line.strip())
        if m:
            raw_title = m.group(1).strip()
            if raw_title.startswith("RUN HEADER"):
                current_key = "RUN HEADER"
            elif raw_title.startswith("CONFIG"):
                current_key = "CONFIG"
            elif raw_title.startswith("RUNTIME LOG"):
                current_key = "RUNTIME LOG"
            elif raw_title.startswith("SUMMARY"):
                current_key = "SUMMARY"
            elif raw_title.startswith("EVENTS"):
                current_key = "EVENTS"
            elif raw_title.startswith("FRAMES"):
                current_key = "FRAMES"
            elif raw_title.startswith("EPOCHS"):
                current_key = "EPOCHS"
            else:
                current_key = raw_title
            sections[current_key] = []
            continue
        if close_pat.match(line.strip()):
            current_key = None
            continue
        if current_key is not None:
            sections[current_key].append(line)
    return sections


def _extract_summary_json(summary_lines: list[str]) -> Optional[dict[str, Any]]:
    for line in summary_lines:
        if line.lstrip().startswith("JSON"):
            parts = line.split(":", 1)
            if len(parts) == 2:
                try:
                    return json.loads(parts[1].strip())
                except json.JSONDecodeError:
                    return None
    return None


def _parse_config_flags(config_lines: list[str]) -> dict[str, Any]:
    """Extract key boolean & threshold flags from CONFIG (COMPACT)."""
    flags: dict[str, Any] = {}
    joined = "\n".join(config_lines)

    for key, pat in (
        ("cuda_graph", r"cuda_graph=(true|false)"),
        ("z_cache", r"z_cache=(true|false)"),
        ("async_io", r"async_io=(true|false)"),
        ("sensor_enabled", r"sensor=\((on|off)"),
        ("skip_enabled", r"skip=\((on|off)"),
        ("guard_enabled", r"\[guard\]\s+(on|off)"),
    ):
        m = re.search(pat, joined, flags=re.IGNORECASE)
        if m:
            flags[key] = m.group(1).lower() in ("true", "on")

    ckpt_m = re.search(r"ckpt=(\S+)", joined)
    if ckpt_m:
        flags["checkpoint"] = ckpt_m.group(1)

    return flags


def _parse_frames_table(frame_lines: list[str]) -> pd.DataFrame:
    """Parse Markdown FRAMES table into a typed DataFrame."""
    rows: list[dict[str, Any]] = []
    headers: Optional[list[str]] = None

    for line in frame_lines:
        stripped = line.strip()
        if not stripped.startswith("|") or not stripped.endswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if headers is None:
            headers = cells
            continue
        if all(set(c) <= {"-", ":"} for c in cells):
            continue
        if all(c == "..." for c in cells):
            continue
        if len(cells) != len(headers):
            continue

        raw_map = dict(zip(headers, cells))
        bbox_parts = [p.strip() for p in raw_map.get("bbox [x,y,w,h]", "0,0,0,0").split(",")]
        try:
            row: dict[str, Any] = {
                "frame_id": int(raw_map["f"]),
                "total_ms": float(raw_map["tot"]),
                "pre_ms": float(raw_map["pre"]),
                "gpu_ms": float(raw_map["gpu"]),
                "post_ms": float(raw_map["post"]),
                "io_ms": float(raw_map["io"]),
                "score": float(raw_map["scr"]),
                "state": "SKIP-KF" if raw_map["state"] == KALMAN_SKIP_LABEL else raw_map["state"],
                "dt_z": float(raw_map["dt_z"]),
                "search_scale": float(raw_map["scl"]),
                "x": float(bbox_parts[0]) if len(bbox_parts) == 4 else 0.0,
                "y": float(bbox_parts[1]) if len(bbox_parts) == 4 else 0.0,
                "w": float(bbox_parts[2]) if len(bbox_parts) == 4 else 0.0,
                "h": float(bbox_parts[3]) if len(bbox_parts) == 4 else 0.0,
            }
            if "preset" in raw_map:
                row["preset"] = _LEGACY_PRESETS.get(raw_map["preset"], raw_map["preset"])
            rows.append(row)
        except (ValueError, KeyError):
            continue

    return pd.DataFrame(rows)


def _parse_events_section(event_lines: list[str]) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in event_lines:
        m = _EVENT_LINE_RE.match(line.strip())
        if not m:
            continue
        start_f = int(m.group(3))
        end_f = int(m.group(4)) if m.group(4) else start_f
        events.append(
            {
                "episode_id": int(m.group(1)),
                "preset": _LEGACY_PRESETS.get(m.group(2), m.group(2)),
                "start_frame": start_f,
                "end_frame": end_f,
                "duration_frames": int(m.group(5)),
                "phases": m.group(6).strip(),
                "max_dt_z": float(m.group(7)),
                "max_scale": float(m.group(8)),
                "outcome": m.group(9).strip(),
            }
        )
    return events


def parse_track_log(path: Path) -> Optional[dict[str, Any]]:
    """Parse one logs/track/**/*.log file; returns None cleanly for 0-byte or malformed logs."""
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    sections = _split_sections(text)
    if "SUMMARY" not in sections:
        return None
    summary_json = _extract_summary_json(sections["SUMMARY"])
    if not summary_json:
        return None

    header_info: dict[str, Any] = {}
    for line in sections.get("RUN HEADER", []):
        if m := _HEADER_RUN_RE.match(line.strip()):
            header_info["run_id"] = m.group(1).strip()
            header_info["timestamp"] = m.group(2).strip()
            header_info["script"] = m.group(3).strip()
        elif m := _HEADER_ENV_RE.match(line.strip()):
            header_info["env"] = m.group(1).strip()
        elif m := _HEADER_GPU_RE.match(line.strip()):
            gpu_str = m.group(1).strip()
            header_info["gpu_line"] = gpu_str
            header_info["gpu_full"] = gpu_str.split("(")[0].strip()
            tc_m = re.search(r"TC=(True|False)", gpu_str)
            if tc_m:
                header_info["has_tensor_cores"] = tc_m.group(1) == "True"
        elif m := _HEADER_MODEL_RE.match(line.strip()):
            header_info["model_name"] = m.group(1).strip()
            header_info["params_m"] = float(m.group(2))
            header_info["checkpoint"] = m.group(3).strip()
        elif m := _HEADER_INPUT_RE.match(line.strip()):
            header_info["input_rel"] = m.group(1).strip()

    cfg_flags = _parse_config_flags(sections.get("CONFIG", []))
    frames_df = _parse_frames_table(sections.get("FRAMES", []))
    events = _parse_events_section(sections.get("EVENTS", []))

    is_ablation = "presets" in summary_json and isinstance(summary_json["presets"], dict)
    if is_ablation:
        _normalize_ablation(summary_json)
    display_mode = summary_json.get("display_mode")
    if not display_mode:
        if is_ablation or header_info.get("script") in {"scripts.benchmark_ablation", "trackingmamba.evaluation.ablation"}:
            display_mode = "headless_pure"
        elif float(summary_json.get("avg_io_ms", 0.0)) >= 5.0:
            display_mode = "live"
        else:
            display_mode = "headless_hud"

    return {
        "log_path": str(path),
        "log_name": path.name,
        "is_ablation": is_ablation,
        "header": header_info,
        "config_flags": cfg_flags,
        "summary": summary_json,
        "display_mode": display_mode,
        "events": events,
        "frames_df": frames_df,
    }


def _parse_epochs_table(epoch_lines: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    headers: Optional[list[str]] = None

    for line in epoch_lines:
        stripped = line.strip()
        if not stripped.startswith("|") or not stripped.endswith("|"):
            continue
        cells = [c.strip() for c in stripped.strip("|").split("|")]
        if headers is None:
            headers = cells
            continue
        if all(set(c) <= {"-", ":"} for c in cells):
            continue
        if len(cells) != len(headers):
            continue

        raw = dict(zip(headers, cells))
        try:
            val_iou = float(raw["ValIoU"])
            rows.append(
                {
                    "epoch": int(raw["Ep"]),
                    "stage": str(raw["Stage"]),
                    "head_lr": float(raw["HeadLR"]),
                    "backbone_lr": float(raw["BBLR"]),
                    "train_loss": float(raw["TrLoss"]),
                    "train_focal": float(raw["TrFoc"]),
                    "train_box": float(raw["TrBox"]),
                    "train_kd": float(raw["TrKD"]),
                    "val_loss": float(raw["ValLoss"]),
                    "val_iou": val_iou,
                    "val_iou_pct": round(val_iou * 100.0, 3),
                    "val_op50": float(raw["OP50%"]),
                    "val_cerr_px": float(raw["CErr"]),
                    "vram_mb": float(raw["VRAM"]),
                    "elapsed_s": float(raw["Sec"]),
                    "checkpoint": str(raw.get("Checkpoint", "")),
                }
            )
        except (ValueError, KeyError):
            continue

    return pd.DataFrame(rows)


def parse_finetune_log(path: Path) -> Optional[dict[str, Any]]:
    """Parse one logs/finetune/**/*.log file; returns None cleanly for 0-byte or malformed logs."""
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    sections = _split_sections(text)
    if "SUMMARY" not in sections or "EPOCHS" not in sections:
        return None
    summary_json = _extract_summary_json(sections["SUMMARY"])
    if not summary_json:
        return None

    epochs_df = _parse_epochs_table(sections["EPOCHS"])
    if epochs_df.empty:
        return None

    header_info: dict[str, Any] = {}
    for line in sections.get("RUN HEADER", []):
        s = line.strip()
        if m := _HEADER_RUN_RE.match(s):
            header_info["run_id"] = m.group(1).strip()
            header_info["timestamp"] = m.group(2).strip()
        elif m := _HEADER_GPU_RE.match(s):
            header_info["gpu_line"] = m.group(1).strip()
        elif m := _HEADER_DATA_RE.match(s):
            header_info["train_pairs"] = int(m.group(1))
            header_info["val_pairs"] = int(m.group(2))
            header_info["smoke_test"] = m.group(3) == "True"
        elif m := _HEADER_OUTPUT_RE.match(s):
            header_info["s2t_run_number"] = int(m.group(1))

    s2t_num = summary_json.get("s2t_run_number", header_info.get("s2t_run_number"))
    rel_label = f"Small-to-Tiny #{s2t_num}" if s2t_num is not None else f"{path.parent.parent.name}/{path.parent.name}/{path.stem}"
    train_pairs = header_info.get("train_pairs", 0)
    eff_bs = summary_json.get("effective_batch_size", 0)
    run_label = f"{rel_label} ({train_pairs}tr, bs={eff_bs})" if train_pairs else rel_label

    epochs_df = epochs_df.copy()
    epochs_df["log_path"] = str(path)
    epochs_df["run_label"] = run_label
    epochs_df["s2t_run_number"] = s2t_num if s2t_num is not None else -1
    epochs_df["smoke_test"] = bool(summary_json.get("smoke_test", header_info.get("smoke_test", False)))
    epochs_df["gpu_name"] = str(summary_json.get("gpu_name", ""))
    epochs_df["precision"] = str(summary_json.get("precision", ""))
    epochs_df["effective_batch_size"] = int(eff_bs)

    return {
        "log_path": str(path),
        "run_label": run_label,
        "s2t_run_number": s2t_num,
        "smoke_test": bool(summary_json.get("smoke_test", header_info.get("smoke_test", False))),
        "header": header_info,
        "summary": summary_json,
        "epochs_df": epochs_df,
    }


def load_all_track_logs(logs_dir: Path) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Scan all logs/track/**/*.log files and return a flat summary DataFrame + full parsed records."""
    track_root = logs_dir / "track"
    if not track_root.is_dir():
        return pd.DataFrame(), []

    parsed: list[dict[str, Any]] = []
    flat_rows: list[dict[str, Any]] = []

    for log_file in sorted(track_root.rglob("*.log")):
        item = parse_track_log(log_file)
        if item is None:
            continue
        parsed.append(item)
        s = item["summary"]
        h = item["header"]
        cfg = item["config_flags"]
        if item["is_ablation"]:
            continue
        states = s.get("state_counts", {})
        flat_rows.append(
            {
                "log_path": str(log_file.relative_to(logs_dir.parent)) if log_file.is_relative_to(logs_dir.parent) else str(log_file),
                "timestamp": h.get("timestamp", ""),
                "tag": s.get("tag") or "",
                "display_mode": item["display_mode"],
                "model_name": s.get("model_name", h.get("model_name", "")),
                "params_m": float(s.get("params_m", h.get("params_m", 0.0))),
                "checkpoint": cfg.get("checkpoint", h.get("checkpoint", "")),
                "gpu_name": s.get("gpu_name", h.get("gpu_full", "")),
                "precision": s.get("precision", ""),
                "cuda_graph": bool(s.get("cuda_graph", cfg.get("cuda_graph", False))),
                "sensor_enabled": cfg.get("sensor_enabled"),
                "skip_enabled": cfg.get("skip_enabled"),
                "guard_enabled": cfg.get("guard_enabled"),
                "video": s.get("video", ""),
                "measured_frames": int(s.get("measured_frames", 0)),
                "e2e_fps": float(s.get("e2e_fps", 0.0)),
                "pure_infer_fps": float(s.get("pure_infer_fps", 0.0)),
                "avg_total_ms": float(s.get("avg_total_ms", 0.0)),
                "avg_pre_ms": float(s.get("avg_pre_ms", 0.0)),
                "avg_gpu_ms": float(s.get("avg_gpu_ms", 0.0)),
                "avg_post_ms": float(s.get("avg_post_ms", 0.0)),
                "avg_io_ms": float(s.get("avg_io_ms", 0.0)),
                "p95_latency_ms": float(s.get("p95_latency_ms", 0.0)),
                "peak_vram_mb": float(s.get("peak_vram_mb", 0.0)),
                "avg_score": float(s.get("avg_score", 0.0)),
                "min_score": float(s.get("min_score", 0.0)),
                "skip_pct": float(s.get("skip_pct", 0.0)),
                "avg_dt_z": float(s.get("avg_dt_z", 0.0)),
                "occ_frames": int(states.get("OCCLUDED", 0)),
                "redet_frames": int(states.get("RE-DETECT", 0)),
                "occ_episodes": len(item["events"]),
            }
        )

    return pd.DataFrame(flat_rows), parsed


def load_all_finetune_logs(logs_dir: Path) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Scan all logs/finetune/**/*.log files and return concatenated epochs DataFrame + run records."""
    ft_root = logs_dir / "finetune"
    if not ft_root.is_dir():
        return pd.DataFrame(), []

    runs: list[dict[str, Any]] = []
    dfs: list[pd.DataFrame] = []
    for log_file in sorted(ft_root.rglob("*.log")):
        item = parse_finetune_log(log_file)
        if item is None:
            continue
        runs.append(item)
        dfs.append(item["epochs_df"])

    combined = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    return combined, runs


# Older ablation exports used experiment numbers. Normalize them only on read.
_LEGACY_PRESETS = {
    "Exp0_Baseline": "Eager baseline",
    "Exp1_Engineering": "Optimized inference",
    "Exp2a_GuardOnly": "Occlusion recovery",
    "Exp2b_SkipOnly": "Frame skipping",
    "Exp2c_Full": "Recovery + skipping",
}
_LEGACY_PARITY = {
    "exp1_vs_exp0_max_bbox_diff_px": "optimized_vs_baseline_max_bbox_diff_px",
    "exp1_vs_exp0_parity_pass": "optimized_vs_baseline_parity_pass",
}


def _normalize_ablation(data: dict[str, Any]) -> None:
    presets = data.get("presets")
    if isinstance(presets, dict):
        data["presets"] = {_LEGACY_PRESETS.get(k, k): v for k, v in presets.items()}
    for old, new in _LEGACY_PARITY.items():
        if old in data:
            data.setdefault(new, data.pop(old))


def load_benchmark_jsons(bench_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Load structured JSON outputs from upstream, ablation, and sot_eval subdirectories."""
    result: dict[str, list[dict[str, Any]]] = {
        "upstream": [],
        "ablation": [],
        "sot_eval": [],
    }
    patterns = {
        "upstream": ("upstream", "*_bench.json"),
        "ablation": ("ablation", "*.json"),
        "sot_eval": ("sot_eval", "*_summary.json"),
    }
    for key, (subdir, glob_pat) in patterns.items():
        folder = bench_dir / subdir
        files = sorted(folder.glob(glob_pat))
        # Older local exports used a versioned directory. Identify the baseline
        # by its original checkpoint, never by a local version label.
        historical = key == "upstream" and not files
        if historical:
            files = sorted(bench_dir.glob("legacy_*/*_bench.json"))
        for jf in files:
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    logger.warning("Expected a JSON object in %s", jf.name)
                    continue
                if historical:
                    if data.get("checkpoint") != "TrackingMamba_ep0297.pth.tar":
                        continue
                    data.update(source="upstream", model_name="TrackingMamba (Vim-Small)")
                if key == "ablation":
                    _normalize_ablation(data)
                data["_file"] = str(jf)
                result[key].append(data)
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Skipping malformed benchmark JSON %s: %s", jf.name, exc)
    return result
