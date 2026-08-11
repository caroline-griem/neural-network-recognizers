#!/usr/bin/env bash
# experiments/analysis/plot_fixed_k_dilution.bash

set -euo pipefail
. experiments/include.bash

cd src
. recognizers/functions.bash

PLOT_OUT_DIR=$FIGURES_DIR/fixed_k_plots
mkdir -p "$PLOT_OUT_DIR"

# Timestamp tag for output file (to avoid overwriting)
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

DILUTION_PNG="$PLOT_OUT_DIR/unified_fixed_k_dilution_${TIMESTAMP}.png"
MAX_PNG="$PLOT_OUT_DIR/unified_fixed_k_max_${TIMESTAMP}.png"

echo "making plots with timestamp: ${TIMESTAMP}"

# Run standard mean/stddev plot
python recognizers/analysis/plot_fixed_k_dilution.py \
  --languages "${FIXED_K_LANGUAGES[@]}" \
  --models-root "$BASE_DIR/models" \
  --architectures "${FIXED_K_ARCHITECTURES[@]}" \
  --lengths "${DILUTION_LENGTHS[@]}" \
  --trials "${TRIALS[@]}" \
  --output-png "$DILUTION_PNG"

# Run max/peak plot
python recognizers/analysis/plot_fixed_k_dilution_max.py \
  --languages "${FIXED_K_LANGUAGES[@]}" \
  --models-root "$BASE_DIR/models" \
  --architectures "${FIXED_K_ARCHITECTURES[@]}" \
  --lengths "${DILUTION_LENGTHS[@]}" \
  --trials "${TRIALS[@]}" \
  --output-png "$MAX_PNG"

echo "Plots saved to:"
echo "  - Mean/StdDev: $DILUTION_PNG"
echo "  - Max:    $MAX_PNG"