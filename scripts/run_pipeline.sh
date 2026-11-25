#!/usr/bin/env bash
# End-to-end serialized inference & post-processing entrypoint.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if [ "$#" -lt 4 ]; then
  echo "Usage: bash scripts/run_pipeline.sh <IMAGE_DIR> <WEIGHTS_CKPT> <PRIORS_JSON> <OUTPUT_DIR> [GPU_ID] [EXTRA_ARGS...]"
  echo ""
  echo "Example:"
  echo "  bash scripts/run_pipeline.sh ./data/test ./weights/model_soup.ckpt ./outputs/priors.json ./work_dir 0"
  exit 2
fi

IMAGE_DIR="$1"
WEIGHTS_CKPT="$2"
PRIORS_JSON="$3"
OUTPUT_DIR="$4"
GPU_ID="${5:-0}"
shift $(( $# >= 5 ? 5 : $# ))

PYTHONPATH="$REPO_ROOT" python -m src.postprocess.pipeline \
  --images "$IMAGE_DIR" \
  --weights "$WEIGHTS_CKPT" \
  --priors "$PRIORS_JSON" \
  --out "$OUTPUT_DIR" \
  --gpu "$GPU_ID" \
  "$@"
