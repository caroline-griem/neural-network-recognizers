import argparse
import json
import math
import pathlib
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def get_accuracies(model_dir, trials, lengths):
    """Extracts accuracies for an architecture folder across all seeds."""
    all_accuracies = []
    splits = ['test'] + [f'test-{n}' for n in lengths]
    
    for trial in trials:
        trial_row = []
        trial_dir = pathlib.Path(model_dir) / str(trial)
        
        for split in splits:
            scores_path = trial_dir / 'eval' / f'{split}.json'
            try:
                with scores_path.open() as fin:
                    data = json.load(fin)
                    trial_row.append(data['scores']['recognition_accuracy'])
            except (FileNotFoundError, json.JSONDecodeError, KeyError):
                break
        
        if len(trial_row) == len(splits):
            all_accuracies.append(trial_row)
            
    return np.array(all_accuracies)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--languages', nargs='+', required=True, help="List of fixed-k languages")
    parser.add_argument('--models-root', type=pathlib.Path, required=True, help="Path to models/ directory")
    parser.add_argument('--architectures', nargs='+', required=True, help="Architectures to plot")
    parser.add_argument('--lengths', type=int, nargs='+', required=True, help="Evaluation lengths (n)")
    parser.add_argument('--trials', type=int, nargs='+', required=True, help="Seed trial IDs")
    parser.add_argument('--output-png', type=pathlib.Path, required=True)
    args = parser.parse_args()

    x_labels = ['ID Base'] + [f'n={n}' for n in args.lengths]
    x_coords = np.arange(len(x_labels))

    sns.set_theme(style="whitegrid")
    
    num_plots = len(args.languages)
    
    ncols = min(7, num_plots)
    nrows = math.ceil(num_plots / ncols)

    fig, axes = plt.subplots(
        nrows=nrows, 
        ncols=ncols, 
        figsize=(3.2 * ncols, 3.0 * nrows), 
        sharey=True,
        sharex=True
    )

    if num_plots == 1:
        axes_flat = np.array([axes])
    else:
        axes_flat = axes.flatten()

    #Define other colors if going to expand Fixed-K to other architectures
    color_map = {
        'transformer': '#1f77b4',       # Blue
        'transformer-none': '#ff7f0e',  # Orange
    }
    marker_map = ['o', 's', '^', 'D', 'v']

    for col_idx, lang in enumerate(args.languages):
        ax = axes_flat[col_idx]
        k_val = lang.replace('fixed-k-', '')
        
        for arch_idx, arch in enumerate(args.architectures):
            arch_dir = args.models_root / lang / arch / 'rec' / 'validation-short'
            acc_matrix = get_accuracies(arch_dir, args.trials, args.lengths)
            
            if acc_matrix.size == 0:
                continue
                
            mean = acc_matrix.mean(axis=0)
            std = acc_matrix.std(axis=0)
            
            color = color_map.get(arch, sns.color_palette()[arch_idx % 10])
            marker = marker_map[arch_idx % len(marker_map)]
            
            ax.plot(x_coords, mean, marker=marker, linewidth=2, label=arch, color=color)
            ax.fill_between(x_coords, mean - std, mean + std, color=color, alpha=0.15)

        ax.set_title(f"$k = {k_val}$", fontsize=11, fontweight='bold')
        ax.set_xticks(x_coords)
        ax.set_xticklabels(x_labels, rotation=45, ha='right', fontsize=8)
        ax.set_ylim(-0.05, 1.05)
        
        if col_idx % ncols == 0:
            ax.set_ylabel("Recognition Accuracy", fontsize=10, fontweight='bold')

    for j in range(num_plots, len(axes_flat)):
        fig.delaxes(axes_flat[j])

    fig.suptitle("Fixed-K Performance (Mean & Std Dev)", 
                 fontsize=14, fontweight='bold', y=0.98)

    handles, labels = axes_flat[0].get_legend_handles_labels()
    
    if handles:
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.94), 
                   ncol=len(args.architectures), frameon=True, fontsize=10)

    plt.tight_layout(rect=[0, 0, 1, 0.91])
    
    args.output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output_png, dpi=300, bbox_inches='tight')
    print(f"Saved plot to -> {args.output_png}")

if __name__ == '__main__':
    main()