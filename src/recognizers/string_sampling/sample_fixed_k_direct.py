#!/usr/bin/env python3
# src/recognizers/string_sampling/sample_fixed_k_direct.py
import os
import json
import argparse
import random

def generate_string(length, k, force_accept=None):
    """
    Generates a binary string where position k (0-indexed) is:
    - Always '1' if force_accept is True (string is accepted)
    - Always '0' if force_accept is False (string is rejected)
    - Random if force_accept is None
    """
    chars = [random.choice(['0', '1']) for _ in range(length)]
    
    if force_accept is True:
        chars[k] = '1'
    elif force_accept is False:
        chars[k] = '0'
        
    return " ".join(chars)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--k", type=int, required=True, help="The value of k (0-indexed)")
    parser.add_argument("--num-samples", type=int, default=10000, help="Total strings to generate")
    parser.add_argument("--min-length", type=int, required=True, help="Minimum sequence length")
    parser.add_argument("--max-length", type=int, required=True, help="Maximum sequence length")
    parser.add_argument("--random-seed", type=int, default=123456789)
    args = parser.parse_args()

    random.seed(args.random_seed)
    os.makedirs(args.output, exist_ok=True)

    tok_path = os.path.join(args.output, "main.tok")
    lbl_path = os.path.join(args.output, "labels.txt")
    sym_path = os.path.join(args.output, "next-symbols.jsonl")

    with open(tok_path, "w") as f_tok, open(lbl_path, "w") as f_lbl, open(sym_path, "w") as f_sym:
        for _ in range(args.num_samples):
            length = random.randint(args.min_length, args.max_length)
            
            if length <= args.k:
                length = args.k + 1
            
            is_accept = random.choice([True, False])
            
            string_str = generate_string(length, args.k, force_accept=is_accept)
            f_tok.write(string_str + "\n")
            
            label_val = "1" if is_accept else "0"
            f_lbl.write(label_val + "\n")
            
            # Write a blank list string row to keep file row count identical to main.tok
            # so data-parsing checks pass without unnecessary storage overhead
            f_sym.write("[]\n")

    print(f"saved {args.num_samples} strings to {args.output}")

if __name__ == "__main__":
    main()