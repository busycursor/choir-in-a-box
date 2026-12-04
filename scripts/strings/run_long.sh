#!/bin/bash
# The overnight run: training kept awake (caffeinate), restarted from its last checkpoint if it stops, then
# evaluated. Usage: scripts/strings/run_long.sh <name> <steps> [train.py options: strings=4 init=<run> ...]
cd "$(dirname "$0")/../.." || exit 1
NAME=$1; STEPS=$2; shift 2   # the rest passed on to train.py
PY=engine/strings/.venv/bin/python
export PYTHONPATH=.
for attempt in $(seq 1 20); do
  caffeinate -i -s $PY -W ignore -m chorale.string_net.train "$NAME" "$STEPS" "$@" >> "engine/strings/$NAME.out" 2>&1
  code=$?
  grep -q '^done' "engine/strings/runs/$NAME/log.txt" && break
  echo "attempt $attempt ended with $code, resuming" >> "engine/strings/$NAME.out"
  [ $code -eq 2 ] && break   # non-finite losses: stop, don't loop
  sleep 10
done
caffeinate -i -s $PY -W ignore scripts/strings/evaluate.py "$NAME" "string-net-$NAME" ema >> "engine/strings/$NAME.out" 2>&1
echo "finished" >> "engine/strings/$NAME.out"
