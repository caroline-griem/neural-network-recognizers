#!/bin/bash
# experiments/analysis/print_encoding_main_tables.bash

set -euo pipefail
. experiments/include.bash

bash experiments/analysis/print_encoding_tables.bash

args=()
for language in "${LANGUAGES[@]}"; do
  # Convert names like 'repeat-01' to clean title format like 'Repeat-01'
  clean_name="$(echo "$language" | awk 'BEGIN{FS=OFS="-"}{for(i=1;i<=NF;i++) $i=toupper(substr($i,1,1)) substr($i,2)}1')"
  target_file="figures/encoding-tables/$language.tex"
  args+=(--language "$clean_name" "$target_file")
done

cd src

python recognizers/analysis/print_encoding_main_table.py \
  "${args[@]}" \
  --main-output "../figures/table2_encoding_summary.tex" \
  --loss-output "../figures/table2_loss_configurations.tex"

echo "Table written to figures/table2_encoding_summary.tex"