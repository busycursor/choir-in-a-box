#!/bin/bash
# Evaluates each 10,000-step snapshot of a run as it lands (averaged weights, quick), summary to <run>.evals
cd "$(dirname "$0")/../.." || exit 1
RUN=$1; STEPS=$2
export PYTHONPATH=.
for n in $(seq 10000 10000 $STEPS); do
  f=$(printf "engine/strings/runs/$RUN/snap-%06d.pt" $n)
  until [ -f "$f" ] || grep -q -E "^done|stopping" "engine/strings/runs/$RUN/log.txt" 2>/dev/null; do sleep 30; done
  [ -f "$f" ] || break
  sleep 5
  scripts/strings/eval_alone.sh "$RUN" "string-net-$RUN-$n" ema quick > "engine/strings/$RUN-eval-$n.txt" 2>&1
  echo "step $n: $(python3 -c "
import json; r = json.load(open('engine/listen/string-net-$RUN-$n/report.json'))
print('; '.join(f\"{k}: {v['median_cents']}c {v['within_50']:.0%} loud {v['loudness_corr']}\" for k, v in r.items() if isinstance(v, dict)))
" 2>&1)" >> "engine/strings/$RUN.evals"
done
