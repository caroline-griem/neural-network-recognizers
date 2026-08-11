# src/recognizers/neural_networks/aggregate_probes.py

import argparse
import csv
import pathlib
import json
from collections import defaultdict

from recognizers.neural_networks.probe_position import probe_single_model

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", type=str, required=True, help="Specific language folder to process")
    parser.add_argument("--architectures", nargs="+", default=None, help="Architectures to include in aggregation")
    args = parser.parse_args()

    project_root = pathlib.Path(__file__).resolve().parents[3]
    models_base = project_root / "data" / "models" / args.language
    extracted_base = project_root / "data" / "extracted_states"
    
    # Save a separate intermediate CSV per language to allow parallel writing
    output_csv = project_root / "data" / "extracted_states" / args.language / "probing_summary.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    
    if not models_base.exists():
        print(f"Language path not found: {models_base}")
        return

    results_grid = defaultdict(lambda: defaultdict(list))
    
    trial_dirs = list(models_base.glob("*/*/*/*"))
    print(f"Processing {len(trial_dirs)} trial configurations for {args.language}...")
    
    for trial_dir in trial_dirs:
        if not (trial_dir / "kwargs.json").exists():
            continue
            
        trial = trial_dir.name
        split = trial_dir.parent.name
        loss = trial_dir.parents[1].name
        arch = trial_dir.parents[2].name
        if args.architectures and arch not in args.architectures:
            continue
        
        group_key = (args.language, arch, loss, split)
        
        try:
            probe_data = probe_single_model(trial_dir, extracted_base)
            if probe_data:
                for layer, metrics in probe_data.items():
                    results_grid[group_key][layer].append(metrics)
        except Exception as e:
            continue

    with open(output_csv, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Language", "Architecture", "Loss_Objective", "Validation_Split", "Layer", "Mean_MAE", "Mean_R2", "Trials_Count"])
        
        for group_key, layers_dict in sorted(results_grid.items()):
            lang, arch, loss, split = group_key
            for layer in sorted(layers_dict.keys()):
                runs = layers_dict[layer]
                if not runs:
                    continue
                mean_mae = sum(r["mae"] for r in runs) / len(runs)
                mean_r2 = sum(r["r2"] for r in runs) / len(runs)
                
                writer.writerow([lang, arch, loss, split, layer, f"{mean_mae:.4f}", f"{mean_r2:.4f}", len(runs)])

if __name__ == "__main__":
    main()
