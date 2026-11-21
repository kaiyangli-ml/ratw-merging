#!/usr/bin/env bash
# Fine-tune one CLIP vision encoder per task with the FusionBench recipe (code/train_clip.py) on the shipped splits.
# Usage: bash code/run_train.sh [task ...]       (default: all 100)
#   env MODEL (default openai/clip-vit-base-patch32; e.g. openai/clip-vit-base-patch16, openai/clip-vit-large-patch14)
#       TAG   (output folder name, default = the part after "openai/"), PYTHON (default python)
#       GRAD_ACCUM (default 1): split each batch of 128 into this many micro-batches, same gradient; ViT-L/14 needs
#                  it on GPUs with < ~120 GB (see README section 8)
# Output: ckpts/<TAG>/<task>/{vision_model/, result.json}. A task with result.json is skipped.
# The 20 FusionBench tasks (code/tasks_fb20.txt) use FusionBench's own class names / templates (classes_fb/),
# the other 80 use classes/.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); PY=${PYTHON:-python}
MODEL=${MODEL:-openai/clip-vit-base-patch32}; TAG=${TAG:-${MODEL#openai/}}
TASKS=("$@"); [ ${#TASKS[@]} -eq 0 ] && mapfile -t TASKS < "$ROOT/code/tasks_all100.txt"
for t in "${TASKS[@]}"; do
  out="$ROOT/ckpts/$TAG/$t"
  if [ -f "$out/result.json" ]; then echo "skip $t (done)"; continue; fi
  head=(); [ -f "$ROOT/classes_fb/$t.json" ] && head=(--head-json "$ROOT/classes_fb/$t.json")
  "$PY" "$ROOT/code/train_clip.py" --task "$t" --model "$MODEL" --schedule cosine --grad-accum "${GRAD_ACCUM:-1}" $([ "${TF32:-0}" = 1 ] && echo --tf32) "${head[@]}" --out "$out"
done
