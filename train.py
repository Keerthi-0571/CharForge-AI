"""Train the bigram character model and write all Week 2 deliverables.

Outputs
    models/bigram_model.npz      the saved model
    results/losses.csv           training and validation loss over time
    results/loss_curve.png       the loss curves
    results/metrics.json         headline numbers
    results/samples_before.txt   10 samples from the untrained model
    results/samples_after.txt    10 samples from the trained model
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from charlm import (BigramModel, build_vocab, count_bigram_loss, load_names,
                    make_pairs, split_names, uniform_baseline)

STARTERS = ["", "", "", "", "", "a", "k", "sh", "m", "ri"]   # 5 free, 5 with a starter


def ten_samples(model, seed=123):
    rng = np.random.default_rng(seed)
    return [model.generate(s, max_new=12, rng=rng) for s in STARTERS]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/names.txt")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="models/bigram_model.npz")
    args = p.parse_args()

    names = load_names(args.data)
    chars, stoi = build_vocab(names)
    train_names, val_names = split_names(names, val_frac=0.1, seed=args.seed)
    x_tr, y_tr = make_pairs(train_names, stoi)
    x_va, y_va = make_pairs(val_names, stoi)
    print(f"{len(names)} names | vocab size {len(chars)} | "
          f"train {len(train_names)} names ({len(x_tr)} pairs) | "
          f"val {len(val_names)} names ({len(x_va)} pairs)")

    model = BigramModel(chars, seed=args.seed)
    before = ten_samples(model)

    history = model.fit(x_tr, y_tr, x_va, y_va, steps=args.steps, lr=args.lr,
                        batch_size=args.batch_size, seed=args.seed)
    for h in history[::5]:
        print(f"step {h['step']:5d} | train {h['train_loss']:.4f} | val {h['val_loss']:.4f}")
    after = ten_samples(model)

    results = Path("results"); results.mkdir(exist_ok=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)

    with open(results / "losses.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["step", "train_loss", "val_loss"])
        w.writeheader()
        w.writerows(history)

    best = min(history, key=lambda h: h["val_loss"])
    c_tr, c_va = count_bigram_loss(x_tr, y_tr, x_va, y_va, len(chars))
    metrics = {
        "names": len(names), "vocab_size": len(chars),
        "train_names": len(train_names), "val_names": len(val_names),
        "train_pairs": int(len(x_tr)), "val_pairs": int(len(x_va)),
        "uniform_baseline_loss": uniform_baseline(len(chars)),
        "initial_train_loss": history[0]["train_loss"], "initial_val_loss": history[0]["val_loss"],
        "best_step": best["step"], "best_train_loss": best["train_loss"], "best_val_loss": best["val_loss"],
        "final_step": history[-1]["step"], "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "count_baseline_train_loss": c_tr, "count_baseline_val_loss": c_va,
        "steps": args.steps, "lr": args.lr, "batch_size": args.batch_size, "seed": args.seed,
    }
    (results / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (results / "samples_before.txt").write_text("\n".join(before) + "\n")
    (results / "samples_after.txt").write_text("\n".join(after) + "\n")

    steps = [h["step"] for h in history]
    plt.figure(figsize=(7, 4))
    plt.plot(steps, [h["train_loss"] for h in history], label="training loss")
    plt.plot(steps, [h["val_loss"] for h in history], label="validation loss")
    plt.axhline(uniform_baseline(len(chars)), color="gray", linestyle=":", label="random guessing")
    plt.axvline(best["step"], color="green", linestyle="--", alpha=0.5, label="best validation")
    plt.xlabel("training step"); plt.ylabel("loss (nats)")
    plt.title("Bigram model: training and validation loss")
    plt.legend(); plt.tight_layout()
    plt.savefig(results / "loss_curve.png", dpi=150)

    print(f"\nBest validation loss {best['val_loss']:.4f} at step {best['step']}")
    print(f"Count-based reference: train {c_tr:.4f} | val {c_va:.4f}")
    print("\nBefore training:", before)
    print("After training: ", after)
    print(f"\nSaved model to {args.out} and results to results/")


if __name__ == "__main__":
    main()
