#!/usr/bin/env bash
# experiments/dataset_generation/submit_prepare_all_fixed_k.bash

set -euo pipefail
. experiments/include.bash

device=cpu

for k in "${FIXED_K_VALS[@]}"; do
  train_min=${FIXED_K_TRAIN_MIN[$k]}
  train_max=${FIXED_K_TRAIN_MAX[$k]}
  
  JOB_TAG="prep-fixed-k-${k}"
  
  submit_job \
    "$JOB_TAG" \
    "$device" \
    --time=1:00:00 \
    -- \
    bash src/recognizers/string_sampling/prepare_fixed_k_grid.bash "$k" "$train_min" "$train_max" "$device" "${DILUTION_LENGTHS[@]}"
done