#!/bin/bash
# The charger can't keep up with full load: pause the string training and evaluation (SIGSTOP) when the battery
# runs low, let them go on (SIGCONT) once it has recharged. Logs every change.
LOW=12; HIGH=30
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
LOG="$ROOT/engine/strings/battery-guard.log"
paused=0
while true; do
  pct=$(pmset -g batt | grep -o '[0-9]*%' | head -1 | tr -d '%')
  pids=$(pgrep -f "chorale.string_net.train|scripts/strings/evaluate.py")
  if [ -n "$pct" ]; then
    if [ $paused -eq 0 ] && [ "$pct" -le $LOW ] && [ -n "$pids" ]; then
      kill -STOP $pids; paused=1; touch "$ROOT/engine/strings/battery-paused"; echo "$(date '+%H:%M') battery $pct%: paused $pids" >> "$LOG"
    elif [ $paused -eq 1 ] && [ "$pct" -ge $HIGH ]; then
      rm -f "$ROOT/engine/strings/battery-paused"; kill -CONT $pids; paused=0; echo "$(date '+%H:%M') battery $pct%: resumed" >> "$LOG"
    elif [ $paused -eq 1 ] && [ -n "$pids" ]; then
      kill -STOP $pids   # anything started while paused waits too
    fi
  fi
  sleep 60
done
