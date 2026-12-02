#!/usr/bin/env bash
# Cola de la tanda sea_natural sobre champion_natural.yaml. Linea: <name>|<seed>|<notas>
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/linar/miniconda3/envs/env_isaaclab/bin/python
BASE=research/configs/sea_natural/champion_natural.yaml
while IFS='|' read -r NAME SEED NOTES; do
  [ -z "$NAME" ] && continue
  mkdir -p research/runs/sea_natural/$NAME
  echo "[$(date +%H:%M)] START $NAME seed=$SEED"
  $PY research/run_experiment.py --base "$BASE" --config research/configs/sea_natural/$NAME.yaml \
    --name "$NAME" --notes "$NOTES" --seed "$SEED" > research/runs/sea_natural/$NAME/console.log 2>&1
  echo "[$(date +%H:%M)] END $NAME rc=$? $(grep -m1 'score =' research/runs/sea_natural/$NAME/console.log)"
done < "$1"
echo DONE
