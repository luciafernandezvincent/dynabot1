#!/usr/bin/env bash
# Corre un experimento de la tanda sea_natural: bash research/run_sea.sh <name> "<notas>" [base]
set -uo pipefail
cd "$(dirname "$0")/.."
NAME=$1; NOTES=$2; BASE=${3:-research/configs/sea_natural/baseline_sea.yaml}
mkdir -p research/runs/sea_natural/$NAME
/home/linar/miniconda3/envs/env_isaaclab/bin/python research/run_experiment.py \
  --base "$BASE" --config research/configs/sea_natural/$NAME.yaml --name "$NAME" --notes "$NOTES" \
  > research/runs/sea_natural/$NAME/console.log 2>&1
tail -22 research/runs/sea_natural/$NAME/console.log
