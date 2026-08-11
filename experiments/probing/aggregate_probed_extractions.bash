#!/bin/bash
#SBATCH --job-name=parallel_probes
#SBATCH --output=job-outputs/agg-probe-%A_%a.out
#SBATCH --error=job-outputs/agg-probe-%A_%a.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --partition=hslinux

source experiments/include.bash

# Get the unique language for this specific array worker
LANGUAGE=${LANGUAGES[$SLURM_ARRAY_TASK_ID]}

if [ -z "$LANGUAGE" ]; then
    echo "Out of bounds."
    exit 1
fi

echo "Running parallel Transformer probing matrix for language: ${LANGUAGE}"

python src/recognizers/neural_networks/aggregate_probes.py \
    --language "$LANGUAGE" \
    --architectures "${PROBING_ARCHITECTURES[@]}"

echo "Done with ${LANGUAGE}"
