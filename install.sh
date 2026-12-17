#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "$0")" && pwd -P)"
profile="${1:-tracking}"
case "$profile" in
    base) package="$root" ;;
    tracking|training|analysis|all) package="$root[$profile]" ;;
    -h|--help)
        echo "Usage: $0 [base|tracking|training|analysis|all] (default: tracking)"
        echo "Uses an activated venv or creates .venv with PYTHON (Python 3.12+, including 3.13)."
        exit 0 ;;
    *) echo "Choose base, tracking, training, analysis or all." >&2; exit 2 ;;
esac
if [[ $# -gt 1 ]]; then echo "Expected a single installation profile." >&2; exit 2; fi

env_dir="${VIRTUAL_ENV:-$root/.venv}"
py="$env_dir/bin/python"
check_python() {
    "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' || {
        echo "Python 3.12+ required. Check interpreter $1 or set PYTHON=python3.13." >&2
        exit 1
    }
}
if [[ ! -x "$py" ]]; then
    interpreter="${PYTHON:-}"
    if [[ -z "$interpreter" ]]; then
        for candidate in python3.12 python3.13 python3; do
            if command -v "$candidate" >/dev/null; then interpreter="$candidate"; break; fi
        done
    fi
    check_python "$interpreter"
    "$interpreter" -m venv "$env_dir"
elif [[ -n "${PYTHON:-}" ]]; then
    version='import sys; print(sys.version_info[:2])'
    if [[ "$("$py" -c "$version")" != "$("$PYTHON" -c "$version")" ]]; then
        echo "Existing $env_dir uses a different Python version. Activate a matching venv." >&2
        exit 1
    fi
fi
check_python "$py"
"$py" --version
if [[ "$profile" == tracking || "$profile" == training || "$profile" == all ]]; then
    # Mamba extension builds need to import the selected PyTorch during installation.
    "$py" -m pip install 'setuptools>=68' wheel packaging ninja
    if ! "$py" -c 'import torch, torchvision' 2>/dev/null; then
        "$py" -m pip install torch==2.10.0 torchvision==0.25.0 \
            --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
    fi
    "$py" -m pip install --no-build-isolation -e "$package"
else
    "$py" -m pip install -e "$package"
fi
printf 'Installed %s in %s\n' "$profile" "$env_dir"
