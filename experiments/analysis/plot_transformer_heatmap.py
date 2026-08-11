import os
import json
import glob
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

ACCURACY_KEY = "recognition_accuracy" 

BASE_DIR = "data/models"
OUTPUT_PATH = "data/figures/transformer_positional_encoding_heatmap.png"

LANGUAGES = [
    "even-pairs", "repeat-01", "parity", "cycle-navigation", 
    "modular-arithmetic-simple", "dyck-2-3", "first", "majority", 
    "stack-manipulation", "marked-reversal", "unmarked-reversal", 
    "marked-copy", "missing-duplicate-string", "odds-first", 
    "binary-addition", "binary-multiplication", "compute-sqrt", "bucket-sort"
]

ENCODINGS = {
    "transformer": "Sin.",
    "transformer-rope": "RoPE",
    "transformer-alibi": "ALiBi",
    "transformer-txl": "TXL",
    "transformer-none": "None"
}

VALIDATIONS = ["validation-short", "validation-long"]

def get_max_accuracy(lang, encoding_dir, val_type):
    """Loops through all seed directories (1-10) and extracts the max test accuracy."""
    search_pattern = os.path.join(BASE_DIR, lang, encoding_dir, "rec", val_type, "*", "eval", "test.json")
    json_files = glob.glob(search_pattern)
    
    accuracies = []
    for filepath in json_files:
        try:
            with open(filepath, "r") as f:
                data = json.load(f)
                if "scores" in data and ACCURACY_KEY in data["scores"]:
                    accuracies.append(float(data["scores"][ACCURACY_KEY]))
        except Exception:
            pass 
            
    return max(accuracies) if accuracies else float('nan')

matrix_short = {enc_label: [] for enc_label in ENCODINGS.values()}
matrix_long = {enc_label: [] for enc_label in ENCODINGS.values()}

for lang in LANGUAGES:
    for enc_dir, enc_label in ENCODINGS.items():
        score_short = get_max_accuracy(lang, enc_dir, "validation-short")
        score_long = get_max_accuracy(lang, enc_dir, "validation-long")
        
        matrix_short[enc_label].append(score_short)
        matrix_long[enc_label].append(score_long)

pretty_languages = [l.replace("-", " ").title() for l in LANGUAGES]

df_short = pd.DataFrame(matrix_short, index=pretty_languages)
df_long = pd.DataFrame(matrix_long, index=pretty_languages)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 10), sharey=True)

color_map = "Blues"
min_val = 0.50
max_val = 1.00

# Short Validation 
sns.heatmap(df_short, ax=ax1, annot=True, fmt=".2f", cmap=color_map, 
            vmin=min_val, vmax=max_val, linewidths=0.5, cbar=False)
ax1.set_title("Short Validation\n(Inductive Bias)", fontsize=13, fontweight='bold', pad=15)
ax1.xaxis.tick_top()

# Long Validation 
sns.heatmap(df_long, ax=ax2, annot=True, fmt=".2f", cmap=color_map, 
            vmin=min_val, vmax=max_val, linewidths=0.5, 
            cbar_kws={'label': 'Max Sequence Accuracy Across Seeds'})
ax2.set_title("Long Validation\n(Expressivity)", fontsize=13, fontweight='bold', pad=15)
ax2.xaxis.tick_top()

plt.setp(ax1.get_xticklabels(), rotation=0, fontsize=11)
plt.setp(ax2.get_xticklabels(), rotation=0, fontsize=11)
plt.setp(ax1.get_yticklabels(), rotation=0, fontsize=11)

plt.tight_layout()

os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
print(f"Heatmap saved to: {OUTPUT_PATH}")
