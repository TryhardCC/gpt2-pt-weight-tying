import argparse
import math
import os

import matplotlib
matplotlib.use("Agg") #saves the file without opening a window
import matplotlib.pyplot as plt
import pandas as pd

from config import BATCH_SIZE, WINDOW_LENGTH

TOKENS_PER_STEP = BATCH_SIZE * WINDOW_LENGTH


def summarize(name, df):
    val = df.dropna(subset=["loss_val"])
    train = df.dropna(subset=["loss_train"])
    final_val = val["loss_val"].iloc[-1]
    print(f"{name}:")
    print(f"  final val loss: {final_val:.4f} (perplexity {math.exp(final_val):.1f})")
    print(f"  final train loss (mean of last 50 steps): {train['loss_train'].tail(50).mean():.4f}")
    print(f"  steps: {int(df['step'].max())}, tokens seen: {df['step'].max() * TOKENS_PER_STEP / 1e6:.1f}M")
    print(f"  total time: {df['time_s'].max() / 60:.1f} min, median tokens/s: {train['tokens_per_s'].median():.0f}")
    print(f"  peak memory: {df['peak_memory_mb'].max():.0f} MB")


def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("csvs", nargs="+") #one csv per training; the folder name is the label
    arg_parser.add_argument("--output", default="./resultados/refatoracao/curvas.png")
    args = arg_parser.parse_args()

    figure, (loss_axis, lr_axis) = plt.subplots(2, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, csv_path in enumerate(args.csvs):
        df = pd.read_csv(csv_path)
        name = os.path.basename(os.path.dirname(os.path.abspath(csv_path)))
        color = colors[i % len(colors)]
        summarize(name, df)

        train = df.dropna(subset=["loss_train"])
        val = df.dropna(subset=["loss_val"])
        train_tokens = train["step"] * TOKENS_PER_STEP / 1e6
        smoothed = train["loss_train"].rolling(25, min_periods=1).mean() #raw loss is noisy, one batch per point

        loss_axis.plot(train_tokens, train["loss_train"], color=color, alpha=0.2, linewidth=0.8)
        loss_axis.plot(train_tokens, smoothed, color=color, linewidth=1.5, label=f"{name}: train (moving avg 25)")
        loss_axis.plot(val["step"] * TOKENS_PER_STEP / 1e6, val["loss_val"], color=color, marker="o", linestyle="--", label=f"{name}: validation")
        lr_axis.plot(train_tokens, train["learning_rate"], color=color)

    loss_axis.set_ylabel("loss (cross-entropy, nats)")
    loss_axis.set_ylim(top=10.5)
    loss_axis.grid(alpha=0.3)
    loss_axis.legend()
    lr_axis.set_ylabel("learning rate")
    lr_axis.set_xlabel("tokens seen (millions)")
    lr_axis.grid(alpha=0.3)
    figure.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    figure.savefig(args.output, dpi=150)
    print("figure saved at", args.output)


if __name__ == "__main__":
    main()
