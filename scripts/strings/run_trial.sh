#!/bin/bash
# The short trial: a four-string run of a few thousand steps from the current weights, kept awake (caffeinate),
# then its checks (trial.py: does it follow each input as its data does?). Usage: scripts/strings/run_trial.sh
# <name> <steps> [train.py options]
cd "$(dirname "$0")/../.." || exit 1
NAME=$1; STEPS=$2; shift 2
PY=engine/strings/.venv/bin/python
export PYTHONPATH=.
for attempt in 1 2 3; do
  caffeinate -i -s $PY -W ignore -m chorale.string_net.train "$NAME" "$STEPS" "$@" >> "engine/strings/$NAME.out" 2>&1
  code=$?
  grep -q '^done' "engine/strings/runs/$NAME/log.txt" && break
  echo "attempt $attempt ended with $code" >> "engine/strings/$NAME.out"
  [ $code -eq 2 ] && break
  sleep 10
done
caffeinate -i -s $PY -W ignore scripts/strings/trial.py "$NAME" >> "engine/strings/$NAME.out" 2>&1
echo "trial finished $?" >> "engine/strings/$NAME.out"
