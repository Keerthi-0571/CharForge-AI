"""Generate names from the saved model.

Examples:
    python generate.py                       # 10 names
    python generate.py --starter ka -n 5     # names starting with 'ka'
    python generate.py --temperature 0.7     # safer, more typical names
"""
import argparse

import numpy as np

from charlm import BigramModel


def main():
    p = argparse.ArgumentParser(description="Generate names with the trained bigram model.")
    p.add_argument("--model", default="models/bigram_model.npz")
    p.add_argument("--starter", default="", help="starting characters (letters only)")
    p.add_argument("-n", type=int, default=10, help="how many names")
    p.add_argument("--max-new", type=int, default=12, help="max characters to add")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    try:
        model = BigramModel.load(args.model)
    except FileNotFoundError:
        raise SystemExit(f"Model file not found: {args.model}. Run  python train.py  first.")
    rng = np.random.default_rng(args.seed)
    try:
        for _ in range(args.n):
            print(model.generate(args.starter, args.max_new, args.temperature, rng))
    except ValueError as e:
        raise SystemExit(f"Error: {e}")


if __name__ == "__main__":
    main()
