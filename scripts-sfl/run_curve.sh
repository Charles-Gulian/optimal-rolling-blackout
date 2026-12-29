#!/usr/bin/env bash
# Learning curve: fixed val 2015 / test 2016-2020, training window extended backwards.
#   bash scripts-sfl/run_curve.sh [config] [modes] [seeds]
# e.g.  ARCH=perbus MIX=0.5 bash scripts-sfl/run_curve.sh RTS-SFL "mse sfl dual" "0 1 2"
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/opt/anaconda3/envs/weather-env/bin/python
CONFIG=${1:-RTS-SFL}
MODES=${2:-"mse sfl dual cost"}
SEEDS=${3:-"0"}
EPOCHS=${EPOCHS:-150}
SFL_START=${SFL_START:-100}
LAM=${LAM:-0.1}
ARCH=${ARCH:-perbus}
MIX=${MIX:-0.5}
VAL="2015"
TEST="2016 2017 2018 2019 2020"
declare -a STARTS=(2013 2011 2007 2001)
mkdir -p "results/sfl/$CONFIG/runs"

for start in "${STARTS[@]}"; do
  train=$(seq -s ' ' "$start" 2014)
  n=$((2014 - start + 1))
  for mode in $MODES; do
    for seed in $SEEDS; do
      name="${ARCH}_${mode}_${n}yr_lam${LAM}_mix${MIX}_s${seed}"
      if [[ -f "results/sfl/$CONFIG/runs/$name/metrics.json" ]]; then echo "skip $name"; continue; fi
      echo "=== $name (train $start-2014)"
      $PY scripts-sfl/train.py --config "$CONFIG" --mode "$mode" --train-years $train --val-years $VAL \
        --test-years $TEST --epochs "$EPOCHS" --sfl-start "$SFL_START" --lam "$LAM" --arch "$ARCH" --dual-mix "$MIX" \
        --seed "$seed" --name "$name" 2>&1 | grep -v "UserWarning\|warnings.warn" | tee "results/sfl/$CONFIG/runs/$name.log"
    done
  done
done
