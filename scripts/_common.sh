#!/usr/bin/env bash
# Shared by the launchers. Leave the working directory intact for relative video paths.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -n "${VIRTUAL_ENV:-}" ]]; then
        PYTHON="$VIRTUAL_ENV/bin/python"
    elif [[ -x "$ROOT/.venv/bin/python" ]]; then
        PYTHON="$ROOT/.venv/bin/python"
    else
        PYTHON=python3
    fi
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

run_model() {
    local module="$1"
    shift
    case "${1:-}" in
        tiny|small)
            local model="$1"
            shift
            set -- --config "$ROOT/configs/vim_$model.toml" "$@"
            ;;
        -h|--help) echo "Usage: $0 [tiny|small] [options]  (default: small)" ;;
        ''|-*) ;;
        *) echo "Unknown model '$1'. Choose tiny or small." >&2; exit 2 ;;
    esac
    exec "$PYTHON" -m "$module" "$@"
}
