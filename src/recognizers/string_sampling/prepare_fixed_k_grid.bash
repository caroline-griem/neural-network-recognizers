#!/usr/bin/env bash
# src/recognizers/string_sampling/prepare_fixed_k_grid.bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
base_dir="$REPO_ROOT/data"

. "$SCRIPT_DIR/../functions.bash"

usage() {
  echo "Usage: $0 <k> <train-min-length> <train-max-length> <device> [test-lengths...]"
}

k=${1-}
train_min_length=${2-}
train_max_length=${3-}
device=${4-}
if ! shift 4; then
  usage >&2
  exit 1
fi

test_lengths=("$@")
language="fixed-k-$k"
language_dir=$(get_language_dir "$base_dir" "$language")

mkdir -p "$language_dir"

python "$SCRIPT_DIR/../hand_picked_languages/save_automaton.py" \
  --name "$language" \
  --output "$language_dir/automaton.pt"

python "$SCRIPT_DIR/sample_fixed_k_direct.py" \
  --output "$language_dir" \
  --k "$k" \
  --num-samples 10000 \
  --min-length "$train_min_length" \
  --max-length "$train_max_length" \
  --random-seed 123456789

python "$SCRIPT_DIR/sample_fixed_k_direct.py" \
  --output "$language_dir/datasets/validation-short" \
  --k "$k" \
  --num-samples 1000 \
  --min-length "$train_min_length" \
  --max-length "$train_max_length" \
  --random-seed 987654321

python "$SCRIPT_DIR/sample_fixed_k_direct.py" \
  --output "$language_dir/datasets/test" \
  --k "$k" \
  --num-samples 1000 \
  --min-length "$train_min_length" \
  --max-length "$train_max_length" \
  --random-seed 111213141

for len in "${test_lengths[@]}"; do
  echo "Generating test length: ${len}..."
  target_dir="$language_dir/datasets/test-${len}"
  
  python "$SCRIPT_DIR/sample_fixed_k_direct.py" \
    --output "$target_dir" \
    --k "$k" \
    --num-samples 1000 \
    --min-length "$len" \
    --max-length "$len" \
    --random-seed 555555555
done

# 4. Compile all generated datasets
echo -e "0\n1" > "$language_dir/main.vocab"
bash "$SCRIPT_DIR/../neural_networks/prepare_fixed_k_language.bash" "$language" "${test_lengths[@]}"