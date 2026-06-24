#!/usr/bin/env bash
set -euo pipefail

CONTAINER="${CONTAINER:-internvl}"

docker exec "${CONTAINER}" bash /workspace/invoice-vlm/scripts/run_intern_profile_2b_smoke.sh
