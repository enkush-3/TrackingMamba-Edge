#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/../_common.sh"
run_model trackingmamba.evaluation.evaluate "$@"
