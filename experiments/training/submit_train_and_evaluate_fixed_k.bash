#!/bin/bash
# experiments/training/submit_train_and_evaluate_fixed_k.bash
set -euo pipefail

. experiments/include.bash

LOSS_TERMS=(
  "rec"
)

VALIDATION_SETS=(
  "validation-short"
)

for language in "${FIXED_K_LANGUAGES[@]}"; do
  for architecture in "${FIXED_K_ARCHITECTURES[@]}"; do
    for loss_terms in "${LOSS_TERMS[@]}"; do
      for validation_data in "${VALIDATION_SETS[@]}"; do
        for trial_no in "${TRIALS[@]}"; do
          
          JOB_TAG="train+${language}+${architecture}+${loss_terms//+/_}+${validation_data}+${trial_no}"

          submit_job \
            "$JOB_TAG" \
            gpu \
            --time=12:00:00 \
            -- \
            bash src/recognizers/neural_networks/train_and_evaluate.bash \
              "$BASE_DIR" \
              "$language" \
              "$architecture" \
              "$loss_terms" \
              "$validation_data" \
              "$trial_no" \
              --no-progress
              
        done
      done
    done
  done
done