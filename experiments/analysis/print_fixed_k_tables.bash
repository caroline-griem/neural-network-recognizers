#!/usr/bin/env bash
# experiments/analysis/print_fixed_k_tables.bash
set -euo pipefail
. experiments/include.bash

cd src
. recognizers/functions.bash

OUTPUT_DIR=$FIGURES_DIR/fixed_k_tables
mkdir -p "$OUTPUT_DIR"

refs_file=$FIGURES_DIR/full-tables-refs.tex
includes_file=$BASE_DIR/figures/fixed-k-include.tex

print_refs() {
  echo -n '\cref{'
  local first=true
  for language in "${FIXED_K_LANGUAGES[@]}"; do
    if $first; then first=false; else echo -n ','; fi
    echo -n "tab:fixed-k-$language"
  done
  echo -n '}'
}

print_includes() {
  for language in "${FIXED_K_LANGUAGES[@]}"; do
    local k_val
    k_val=$(echo "$language" | sed 's/fixed-k-//')
    local lang_macro
    lang_macro=$(format_language_name "$language")
    
    echo "\
\\begin{table}[htbp]
    \\centering
    \\caption{Length Dilution Performance Profile for ${lang_macro} (\$k = ${k_val}\$).}
    \\label{tab:fixed-k-$language}
    \\resizebox{\\textwidth}{!}{%
        \\input{figures/fixed_k_tables/$language.tex}%
    }
\\end{table}"
  done
}

print_refs > "$refs_file"
print_includes > "$includes_file"

for language in "${FIXED_K_LANGUAGES[@]}"; do
  output_file=$OUTPUT_DIR/$language.tex
  echo "writing $output_file"
  
  lang_model_dir="$BASE_DIR/models/$language"
  args=()
  
  for architecture in "${FIXED_K_ARCHITECTURES[@]}"; do
    local display_label
    display_label=$(format_row_name "$architecture" "rec" "validation-short")
    
    args+=(--label "$display_label" --inputs)
    for trial_no in "${TRIALS[@]}"; do
      args+=("$lang_model_dir/$architecture/rec/validation-short/$trial_no")
    done
  done
  
  python recognizers/analysis/print_fixed_k_table.py \
    "${args[@]}" \
    --lengths "${DILUTION_LENGTHS[@]}" \
    > "$output_file"
done

echo "Done"