#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/../_common.sh"
case "${1:-}" in
    mx450) shift; exec "$PYTHON" -m trackingmamba.evaluation.mx450 "$@" ;;
    -h|--help) echo "Use '$0 mx450 --help' for the MX450 report." ;;
esac
exec "$PYTHON" -m trackingmamba.evaluation.analysis "$@"
