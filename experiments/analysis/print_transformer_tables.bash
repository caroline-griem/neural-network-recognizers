#!/bin/bash
# experiments/analysis/print_transformer_tables.bash
set -euo pipefail
. experiments/include.bash

cd src
. recognizers/functions.bash

mkdir -p "$FIGURES_DIR/encoding-tables"

OUTPUT_DIR=$FIGURES_DIR/encoding-tables
for language in "${LANGUAGES[@]}"; do
  output_file=$OUTPUT_DIR/$language.tex
  echo "writing $output_file"
  args=()
  for architecture in "${TRANSF_ENCODINGS_ARCHITECTURES[@]}"; do
    for loss_terms in "${LOSS_TERMS[@]}"; do
      for validation_data in "${VALIDATION_SETS[@]}"; do
        args+=(--label "$(format_row_name "$architecture" "$loss_terms" "$validation_data")" --inputs)
        for trial_no in "${TRIALS[@]}"; do
          args+=("$(get_model_dir "$BASE_DIR" "$language" "$architecture" "$loss_terms" "$validation_data" "$trial_no")")
        done
      done
    done
  done
  python recognizers/analysis/print_table.py "${args[@]}" > "$output_file"
done

args=()
for language in "${LANGUAGES[@]}"; do
  args+=( \
    --language "$(format_language_name "$language")" \
    "$FIGURES_DIR"/encoding-tables/"$language".tex \
  )
done

#print_transformer_encodings_main_table.py is currently hardcoded for current configurations, fix if you want to change
python recognizers/analysis/print_transformer_encodings_main_table.py \
  "${args[@]}" \
  --main-output "$FIGURES_DIR"/transformer-encodings-summary.tex
