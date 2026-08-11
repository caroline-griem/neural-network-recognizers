#!/usr/bin/env bash
# src/recognizers/neural_networks/prepare_fixed_k_language.bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
base_dir="$REPO_ROOT/data"

. "$SCRIPT_DIR/../functions.bash"

usage() {
  echo "Usage: $0 <language> [test-lengths...]"
}

language=${1-}
if ! shift 1; then
  usage >&2
  exit 1
fi

test_lengths=("$@")
language_dir=$(get_language_dir "$base_dir" "$language")

flags=()
flags+=(--more-data validation-short)
flags+=(--more-data test)

for len in "${test_lengths[@]}"; do
  if [[ -e "$language_dir/datasets/test-${len}" ]]; then
    flags+=(--more-data "test-${len}")
  fi
done

python "$SCRIPT_DIR/prepare_data.py" \
  --training-data "$language_dir" \
  "${flags[@]}" \
  --never-allow-unk