#!/usr/bin/env bash
set -euo pipefail

CONTAINER="${CONTAINER:-internvl}"

docker exec "${CONTAINER}" bash /workspace/invoice-vlm/scripts/setup_internvl_jetson_container.sh
