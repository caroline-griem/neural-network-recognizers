set -euo pipefail

. src/recognizers/functions.bash

export PYTHONPATH="$(pwd)/src:$(pwd)/rau_source:${PYTHONPATH:-}"

usage() {
  echo "Usage: $0 <language-dir> <model-dir>

Evaluate a saved neural network on a language.
"
}

language_dir=${1-}
model_dir=${2-}
if ! shift 2; then
  usage >&2
  exit 1
fi
extra_args=("$@")

datasets=(test training)

# Dynamically discover any custom length test splits (e.g., test-256, test-512)
if [[ -d "$language_dir/datasets" ]]; then
  # Loop through any directory starting with "test-"
  for dataset_path in "$language_dir/datasets"/test-*; do
    if [[ -d "$dataset_path" ]]; then
      # Extract just the folder name (e.g., test-256) from the full path
      dataset_name=$(basename "$dataset_path")
      datasets+=("$dataset_name")
    fi
  done
fi
eval_dir=$model_dir/eval
mkdir -p "$eval_dir"
python src/recognizers/neural_networks/evaluate.py \
  --training-data "$language_dir" \
  --batching-max-tokens 1024 \
  --load-model "$model_dir" \
  --datasets "${datasets[@]}" \
  --output "$eval_dir" \
  "${extra_args[@]}"
