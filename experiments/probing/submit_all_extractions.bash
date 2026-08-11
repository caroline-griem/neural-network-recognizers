#!/usr/bin/env bash
# experiments/probing/submit_all_extractions.bash

set -euo pipefail
. experiments/include.bash

for architecture in "${PROBING_ARCHITECTURES[@]}"; do
  for language in "${LANGUAGES[@]}"; do
    for loss_terms in "${LOSS_TERMS[@]}"; do
      for validation_data in "${VALIDATION_SETS[@]}"; do
        for trial_no in "${TRIALS[@]}"; do
           
          MODEL_DIR="data/models/${language}/${architecture}/${loss_terms}/${validation_data}/${trial_no}"
           
          if [ ! -d "$MODEL_DIR" ]; then
            continue
          fi

          JOB_TAG="ext+${language:0:5}+${architecture#transformer-}+${trial_no}"

          submit_job \
            "$JOB_TAG" \
            cpu \
            --time=00:15:00 \
            -- \
            python -m recognizers.neural_networks.extract_hidden_states --model-dir "$MODEL_DIR"
               
        done
      done
    done
  done
done