#!/usr/bin/env bash
# Download + convert datasets into data/<task>/ (code/prep.py), then fix the 3 re-split tasks (code/resplit_local.py).
# Usage: bash code/run_prep.sh [task ...]        (default: all 100 of code/tasks_all100.txt)
#   env PYTHON (default: python), HF_DATASETS_CACHE (optional). A task is skipped when data/<task>/meta.json exists.
#   The domainnet_* tasks given together are written in one pass over DomainNet.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); PY=${PYTHON:-python}
TASKS=("$@"); [ ${#TASKS[@]} -eq 0 ] && mapfile -t TASKS < "$ROOT/code/tasks_all100.txt"
todo=(); dn=()
for t in "${TASKS[@]}"; do
  if [ -f "$ROOT/data/$t/meta.json" ]; then echo "skip $t (done)"; continue; fi
  case $t in domainnet_*) dn+=("$t");; *) todo+=("$t");; esac
done
[ ${#dn[@]} -gt 0 ] && "$PY" "$ROOT/code/prep.py" "${dn[@]}"
for t in "${todo[@]}"; do
  "$PY" "$ROOT/code/prep.py" "$t"
  if grep -qx "$t" "$ROOT/code/tasks_resplit.txt"; then "$PY" "$ROOT/code/resplit_local.py" "$t"; fi
done
