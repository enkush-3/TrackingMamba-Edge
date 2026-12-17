"""Shared CLI parser and repeatable `--set section.key=value` TOML override engine."""

import argparse
import ast
import copy
from typing import Any, Sequence


def parse_override_value(raw: str) -> Any:
    """Parse a CLI override value string into bool, int, float, list, None, or str."""
    text = raw.strip()
    if not text:
        return ""

    low = text.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("none", "null"):
        return None

    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                return parsed
        except (ValueError, SyntaxError):
            pass
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [parse_override_value(item) for item in inner.split(",")]

    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        return text[1:-1]

    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    return text


def apply_set_overrides(raw_dict: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply repeatable `section.subkey=value` overrides onto a nested config dict."""
    if not overrides:
        return raw_dict

    updated = copy.deepcopy(raw_dict)
    for spec in overrides:
        if "=" not in spec:
            raise ValueError(f"Invalid --set override '{spec}': expected 'section.key=value'.")
        dotted_key, raw_val = spec.split("=", 1)
        parts = [p.strip() for p in dotted_key.split(".") if p.strip()]
        if not parts:
            raise ValueError(f"Invalid --set key in '{spec}'.")

        cursor = updated
        for key in parts[:-1]:
            if key not in cursor or not isinstance(cursor[key], dict):
                cursor[key] = {}
            cursor = cursor[key]
        cursor[parts[-1]] = parse_override_value(raw_val)
    return updated


def add_common_cli_args(
    parser: argparse.ArgumentParser,
    default_config: str,
    include_dry_run: bool = False,
) -> argparse.ArgumentParser:
    """Attach standard config, repeatable `--set`, and logging CLI flags to a parser."""
    parser.add_argument("--config", type=str, default=default_config, help="Path to TOML configuration file.")
    parser.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="Repeatable config override (e.g., --set train.batch_size=8 --set optimizer.head_lr=0.0005).",
    )
    parser.add_argument(
        "--no-log-file",
        action="store_true",
        help="Disable writing logs/<stage>/YYYY-MM/DD/run-<N>.log.",
    )
    if include_dry_run:
        parser.add_argument("--dry-run", action="store_true", help="Validate config/data without writing outputs.")
    return parser
