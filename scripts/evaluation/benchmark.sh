#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/../_common.sh"
case "${1:-}" in
    upstream|legacy) shift; exec "$PYTHON" -m trackingmamba.evaluation.legacy "$@" ;;
    -h|--help) echo "Use '$0 upstream --help' for the original TrackingMamba baseline." ;;
esac
run_model trackingmamba.evaluation.ablation "$@"
