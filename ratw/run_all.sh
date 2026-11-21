#!/usr/bin/env bash
set -euo pipefail
# Sequential, scheduler-independent reference workflow; parallelize gamma only after Native.
RW_CONFIG=${1:?Usage: bash run_all.sh /absolute/path/config.json}
RW_PYTHON=${RW_PYTHON:-python}
cd "$(dirname "$0")"
"$RW_PYTHON" run.py doctor --config "$RW_CONFIG" --assets
"$RW_PYTHON" run.py init --config "$RW_CONFIG"
"$RW_PYTHON" run.py experts --config "$RW_CONFIG"
while IFS=' ' read -r method tasks; do
 "$RW_PYTHON" run.py native --config "$RW_CONFIG" --method "$method" --n "$tasks"
 for gamma in 0.25 0.5 1 2 3; do
  "$RW_PYTHON" run.py gamma --config "$RW_CONFIG" --method "$method" --n "$tasks" --gamma "$gamma"
 done
 "$RW_PYTHON" run.py final --config "$RW_CONFIG" --method "$method" --n "$tasks"
 "$RW_PYTHON" run.py collect --config "$RW_CONFIG"
done < <("$RW_PYTHON" - "$RW_CONFIG" <<'PY'
import sys
from run import config
c=config(sys.argv[1])
for m in c['methods']:
 for n in c['task_counts']:print(m,n)
PY
)
