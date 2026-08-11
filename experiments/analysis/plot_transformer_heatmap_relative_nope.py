import os
import json
import glob
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

ACCURACY_KEY = "recognition_accuracy" 
BASE_DIR = "data/models"
OUTPUT_PATH = "data/figures/transformer_positional_encoding_heatmap_relative_nope.png"

LANGUAGES = [
    "even-pairs", "repeat-01", "parity", "cycle-navigation", 
    "modular-arithmetic-simple", "dyck-2-3", "first", "majority", 
    "stack-manipulation", "marked-reversal", "unmarked-reversal", 
    "marked-copy", "missing-duplicate-string", "odds-first", 
    "binary-addition", "binary-multiplication", "compute-sqrt", "bucket-sort"
]

ENCODINGS = {
    "transformer": "SPE",
    "transformer-rope": "RoPE",
    "transformer-alibi": "ALiBi",
    "transformer-txl": "TXL",
    "transformer-none": "NoPE"
}

def get_max_accuracy(lang, encoding_dir, val_type):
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
        matrix_short[enc_label].append(get_max_accuracy(lang, enc_dir, "validation-short"))
        matrix_long[enc_label].append(get_max_accuracy(lang, enc_dir, "validation-long"))

pretty_languages = [l.replace("-", " ").title() for l in LANGUAGES]
df_short_abs = pd.DataFrame(matrix_short, index=pretty_languages)
df_long_abs = pd.DataFrame(matrix_long, index=pretty_languages)

df_short_rel = df_short_abs.sub(df_short_abs['NoPE'], axis=0)
df_long_rel = df_long_abs.sub(df_long_abs['NoPE'], axis=0)

sorted_column_order = ["ALiBi", "SPE", "RoPE", "TXL", "NoPE"]
df_short_rel = df_short_rel[sorted_column_order]
df_long_rel = df_long_rel[sorted_column_order]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 10), sharey=True)

diverging_map = "RdBu"
min_delta = -0.40
max_delta = 0.40

# Left Plot: Short Validation
sns.heatmap(
    df_short_rel, ax=ax1, annot=True, fmt="+.2f", cmap=diverging_map, 
    vmin=min_delta, vmax=max_delta, center=0, cbar=False
)
ax1.set_title("Short Validation", fontsize=13, fontweight='bold', pad=15)
ax1.xaxis.tick_top()
ax1.grid(False)

# Right Plot: Long Validation
sns.heatmap(
    df_long_rel, ax=ax2, annot=True, fmt="+.2f", cmap=diverging_map, 
    vmin=min_delta, vmax=max_delta, center=0,
    cbar_kws={'label': 'Accuracy Gain/Loss Compared to NoPE'}
)
ax2.set_title("Long Validation", fontsize=13, fontweight='bold', pad=15)
ax2.xaxis.tick_top()
ax2.grid(False)

plt.setp(ax1.get_xticklabels(), rotation=0, fontsize=11)
plt.setp(ax2.get_xticklabels(), rotation=0, fontsize=11)
plt.setp(ax1.get_yticklabels(), rotation=0, fontsize=11)

plt.tight_layout()
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight")
print(f"heatmap saved to: {OUTPUT_PATH}")
