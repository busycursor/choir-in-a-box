#!/bin/bash
# An evaluation with the GPU to itself: training paused (SIGSTOP) while it runs, then let go on. Two processes on
# this GPU slow each other many times over.
cd "$(dirname "$0")/../.." || exit 1
export PYTHONPATH=.
pkill -STOP -f "chorale.string_net.train"
caffeinate -i -s engine/strings/.venv/bin/python -W ignore scripts/strings/evaluate.py "$@"
code=$?
[ -f engine/strings/battery-paused ] || pkill -CONT -f "chorale.string_net.train"
exit $code
