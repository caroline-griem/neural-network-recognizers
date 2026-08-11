import argparse
import pathlib
import re

def aggregate_results(model_label, validation_type, file_path):
    data = []
    with open(file_path, 'r') as file:
        latex_lines = file.readlines()
        latex_lines = [re.sub(r'\\textbf\{(.*?)\}', r'\1', line) for line in latex_lines]
        
    for line in latex_lines:
        if "Train" in line or "Model" in line:
            continue

        if model_label in line and validation_type in line:
            parts = line.rstrip(' \\\\\n').split('&')
            model_name = parts[0]
            l_test_mean = float(parts[6].split(' $\\pm$ ', 1)[0].strip())
            l_test_max = float(parts[7].strip())
            data.append({
                "Model": model_name,
                "L. Test (Mean)": l_test_mean,
                "L. Test (Max)": l_test_max
            })

    if data:
        match validation_type:
            case 'shortabbrev':
                key = 'L. Test (Mean)'
            case 'longabbrev':
                key = 'L. Test (Max)'
            case _:
                raise ValueError
        best_row_for_loss_term = max(data, key=lambda x: x[key])
        return best_row_for_loss_term[key]
    else:
        return None

def generate_latex_table(language_file_paths):
    model_variants = {
        'SPE': '(SPE)',
        'RoPE': '(RoPE)',
        'ALiBi': '(ALiBi)',
        'TXL': '(TXL)',
        'NoPE': '(NoPE)'
    }
    validation_types = ['shortabbrev', 'longabbrev']
    
    all_results = {}

    for language, file_path in language_file_paths.items():
        results = {m: {'Short': None, 'Long': None} for m in model_variants}

        for m_name, m_label in model_variants.items():
            for val_type in validation_types:
                key = 'Short' if val_type == 'shortabbrev' else 'Long'
                results[m_name][key] = aggregate_results(m_label, val_type, file_path)
        
        all_results[language] = results

    latex_table = "\\begin{tabular}{l" + "c"*5 + "c"*5 + "}\n\\toprule\n"
    latex_table += "& \\multicolumn{5}{c}{Short Validation (Inductive Bias)} & \\multicolumn{5}{c}{Long Validation (Expressivity)} \\\\\n"
    latex_table += "\\cmidrule(lr){2-6} \\cmidrule(lr){7-11}\n"
    latex_table += "Language & SPE & RoPE & ALiBi & TXL & NoPE & SPE & RoPE & ALiBi & TXL & NoPE \\\\\n"
    latex_table += "\\midrule\n"

    for language, results in all_results.items():
        short_vals = [results[m]['Short'] for m in model_variants]
        long_vals = [results[m]['Long'] for m in model_variants]
        
        valid_short = [v for v in short_vals if v is not None and v != 'N/A']
        valid_long = [v for v in long_vals if v is not None and v != 'N/A']
        
        max_short = max(valid_short) if valid_short else -1.0
        max_long = max(valid_long) if valid_long else -1.0

        def format_and_bold(val, max_val):
            if val is None or val == 'N/A':
                return 'N/A'
            if f'{val:.2f}' == f'{max_val:.2f}':
                return f"\\textbf{{{val:.2f}}}"
            return f"{val:.2f}"
        
        short_str = ' & '.join(format_and_bold(v, max_short) for v in short_vals)
        long_str = ' & '.join(format_and_bold(v, max_long) for v in long_vals)
        
        latex_table += f"{language} & {short_str} & {long_str} \\\\\n"

    latex_table += "\\bottomrule\n\\end{tabular}\n"
    return latex_table

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--language', nargs=2, action='append', default=[])
    parser.add_argument('--main-output', type=pathlib.Path, required=True)
    args = parser.parse_args()

    language_file_paths = { language : path for language, path in args.language }
    latex_table = generate_latex_table(language_file_paths)

    print(f'writing {args.main_output}')
    with args.main_output.open('w') as file:
        file.write(latex_table)

if __name__ == '__main__':
    main()