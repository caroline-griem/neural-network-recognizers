import os
import pathlib
import pandas as pd
import matplotlib.pyplot as plt

#Intended to be called from command line directly. Currently hardcoded for SPE and NoPE only

def generate_plots():
    master_csv = pathlib.Path("probing_summary.csv")
    if not master_csv.exists():
        print("Error: probing_summary.csv not found!")
        return

    df = pd.read_csv(
        master_csv, 
        names=["language", "architecture", "loss", "split", "layer", "mae", "r2", "trials"], 
        header=0,
        on_bad_lines='skip'
    )
    
    df = df.dropna(subset=["layer", "r2"])
    df["layer"] = df["layer"].astype(str).str.extract(r'(\d+)').astype(int)
    df["r2"] = pd.to_numeric(df["r2"], errors='coerce')
    df = df.dropna(subset=["r2"])

    output_dir = pathlib.Path("data/figures/probing-trajectories")
    output_dir.mkdir(parents=True, exist_ok=True)

    loss_variants = sorted(df["loss"].unique())

    distinct_colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"] # Red, Blue, Green, Purple
    loss_color_map = {loss: distinct_colors[i % len(distinct_colors)] for i, loss in enumerate(loss_variants)}

    arch_styles = {
        "transformer": {"linestyle": "-", "label_suffix": "SPE"},
        "transformer-none": {"linestyle": "--", "label_suffix": "NoPE"}
    }

    languages = df["language"].unique()

    for lang in languages:
        lang_df = df[df["language"] == lang]
        
        fig, (ax_short, ax_long) = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
        
        for split, ax, title in [("validation-short", ax_short, "Short Validation"), 
                                 ("validation-long", ax_long, "Long Validation")]:
            
            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.set_xlabel("Layer", fontsize=11)
            ax.set_xticks([1, 2, 3, 4, 5])
            
            split_df = lang_df[lang_df["split"] == split]
            
            for loss in loss_variants:
                loss_df = split_df[split_df["loss"] == loss]
                
                for arch in ["transformer", "transformer-none"]:
                    line_df = loss_df[loss_df["architecture"] == arch].sort_values("layer")
                    
                    if not line_df.empty:
                        label = f"{loss} ({arch_styles[arch]['label_suffix']})"
                        ax.plot(line_df["layer"], line_df["r2"], 
                                color=loss_color_map[loss], 
                                linestyle=arch_styles[arch]["linestyle"],
                                marker="o", 
                                markersize=5, 
                                linewidth=1.5,
                                alpha=0.85,
                                label=label)
            
            ax.set_ylim(-0.05, 1.05)
            ax.grid(True, linestyle=":", alpha=0.6)
        
        ax_short.set_ylabel(r"$R^2$ Score", fontsize=12)
        ax_long.legend(bbox_to_anchor=(1.04, 1), loc="upper left", frameon=True, fontsize=9)
        plt.suptitle(f"Positional Accuracy Trajectory: {lang}", fontsize=14, y=0.98, fontweight="bold")
        plt.tight_layout()
        
        fig.savefig(output_dir / f"trajectory_{lang}.png", dpi=200, bbox_inches='tight')
        plt.close(fig)

    print(f"Generated {len(languages)} probing language plots in data/figures/probing-trajectories/")

    fig, (ax_short, ax_long) = plt.subplots(1, 2, figsize=(13, 6), sharey=True)

    for split, ax, title in [("validation-short", ax_short, "Short Validation Strings (All Tasks)"), 
                             ("validation-long", ax_long, "Long Validation Strings (All Tasks)")]:
        
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Layer", fontsize=11)
        ax.set_xticks([1, 2, 3, 4, 5])
        
        for loss in loss_variants:
            loss_df = df[(df["loss"] == loss) & (df["split"] == split)]
            
            for arch in ["transformer", "transformer-none"]:
                arch_df = loss_df[loss_df["architecture"] == arch]
                summary = arch_df.groupby("layer")["r2"].agg(["mean", "sem"]).reset_index()
                
                if not summary.empty:
                    label = f"{loss} ({arch_styles[arch]['label_suffix']})"
                    
                    ax.plot(summary["layer"], summary["mean"], 
                            color=loss_color_map[loss], 
                            linestyle=arch_styles[arch]["linestyle"],
                            marker="s", 
                            markersize=6, 
                            linewidth=2.5, 
                            label=label)
                    
                    ax.fill_between(summary["layer"], summary["mean"] - summary["sem"], summary["mean"] + summary["sem"],
                                    color=loss_color_map[loss], alpha=0.07)
        
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, linestyle=":", alpha=0.6)

    ax_short.set_ylabel(r"Positional Accuracy ($R^2$ Score)", fontsize=12)
    ax_long.legend(bbox_to_anchor=(1.04, 1), loc="upper left", frameon=True, fontsize=9)
    plt.suptitle("Positional Accuracy Trajectory Across Layers", fontsize=14, y=0.98, fontweight="bold")
    plt.tight_layout()

    fig.savefig("data/figures/macro_positional_comparison.png", dpi=300, bbox_inches='tight')
    plt.close(fig)
    print("compiled aggregate probing plot at: data/figures/macro_positional_comparison.png")

if __name__ == "__main__":
    generate_plots()
