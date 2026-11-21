#!/usr/bin/env bash
# ReForge++ rounds on top of an existing anchor: one recovery-score measurement (beta at the previous model) and one
# 200-trial BO refinement per round, with gamma searched jointly with the scales and ridge strengths.
# The argument lists mirror the command lines we used for the paper (scales in [0, 2], ridge strengths in [1e-4, 1e2],
# gamma in [0, G_HI]: G_HI = 3 on ViT-B/32 and 2 on ViT-L/14, 3 rounds, seed 0). Template: set the environment of
# reforge/config.py (BACKBONE, MB_DATA_ROOT, MB_CKPT_ROOT, MB_WORK, MB_RUNS) first, and build the anchor
# (reforge_pp.py anchor <n> iso_cts) from the baseline grid beforehand.
# Usage: bash reforge_pp_rounds.sh <n> <free|assisted> <G_HI> [seed]
#   free = DF-stat (task-vector statistics), assisted = DA-stat (activation statistics)
set -euo pipefail
N=${1:?task count}; SETTING=${2:?free|assisted}; GHI=${3:?upper bound of gamma}; SEED=${4:-0}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RUNS=${MB_RUNS:?set MB_RUNS (results root, see reforge/config.py)}
OUT=$RUNS/rfpp_${N}_${SETTING}_seed${SEED}; mkdir -p "$OUT"
prev=$RUNS/$N/reforge/anchor_iso_cts          # theta^(0): output of reforge_pp.py anchor <n> iso_cts
for r in 1 2 3; do
  python "$HERE/measure_pp.py" "$N" iso_cts --anchor-dir "$prev" --out-dir "$OUT/measure_r$r"
  python "$HERE/reforge_pp.py" refine "$N" --anchor-dir "$prev" --setting "$SETTING" --inner bsum \
      --beta-file "$OUT/measure_r$r/${N}_iso_cts.json" --gamma 0.5 --search-gamma "0.0,$GHI" \
      --seed "$SEED" --trials 200 --scale-range 0.0,2.0 --lambda-range 0.0001,100.0 --out "$OUT/r$r"
  prev=$OUT/r$r                                  # a refine output is a valid --anchor-dir for the next round
done
