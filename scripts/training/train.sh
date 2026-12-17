#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/../_common.sh"
exec "$PYTHON" -m trackingmamba.training.train "$@"
