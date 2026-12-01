#!/usr/bin/env python3

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


REQUIRED_COLUMNS = {
    "step",
    "exact",
    "f1",
    "precision",
    "recall",
}


def parse_run(value):
    """
    Parse a run specification in the form:

        LABEL=path/to/checkpoint_metrics.csv

    Example:

        ModernBERT=experiments/modernbert_384_10pct_checkpoint_trend/checkpoint_metrics.csv
    """

    if "=" not in value:
        raise argparse.ArgumentTypeError(
            "Each --run must use the format LABEL=CSV_FILE"
        )

    label, csv_file = value.split("=", 1)

    label = label.strip()
    csv_file = csv_file.strip()

    if not label:
        raise argparse.ArgumentTypeError(
            "Run label cannot be empty."
        )

    if not csv_file:
        raise argparse.ArgumentTypeError(
            "CSV file path cannot be empty."
        )

    return label, csv_file


def load_run(label, csv_file):
    csv_path = Path(csv_file)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV file not found for {label}: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(
            f"{csv_path} is missing columns: "
            + ", ".join(sorted(missing))
        )

    df = df.sort_values("step").reset_index(drop=True)

    # Convert metric columns to numeric values.
    for column in REQUIRED_COLUMNS:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise",
        )

    return df


def add_training_progress(df):
    """
    Convert checkpoint steps to relative training progress.

    The last evaluated checkpoint is treated as 100%.
    """

    max_step = df["step"].max()

    if max_step <= 0:
        raise ValueError(
            "Maximum checkpoint step must be greater than 0."
        )

    df = df.copy()

    df["progress"] = (
        df["step"] / max_step * 100
    )

    return df


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Plot checkpoint evaluation trends for one or more models."
        )
    )

    parser.add_argument(
        "--run",
        action="append",
        required=True,
        type=parse_run,
        metavar="LABEL=CSV_FILE",
        help=(
            "Model/run label and checkpoint_metrics.csv path. "
            "Use --run multiple times to compare models."
        ),
    )

    parser.add_argument(
        "--metric",
        choices=[
            "f1",
            "precision",
            "recall",
            "exact",
        ],
        default="f1",
        help="Metric to plot. Default: f1",
    )

    parser.add_argument(
        "--x-axis",
        choices=[
            "progress",
            "step",
        ],
        default="progress",
        help=(
            "Use normalized training progress or raw training step "
            "on the x-axis. Default: progress"
        ),
    )

    parser.add_argument(
        "--title",
        default=None,
        help="Optional figure title.",
    )

    parser.add_argument(
        "--output",
        default="checkpoint_trend.png",
        help=(
            "Output image path. "
            "Default: checkpoint_trend.png"
        ),
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Image resolution. Default: 300",
    )

    args = parser.parse_args()

    runs = []

    for label, csv_file in args.run:
        df = load_run(
            label,
            csv_file,
        )

        df = add_training_progress(df)

        runs.append(
            (label, csv_file, df)
        )

    plt.figure(
        figsize=(10, 6)
    )

    for label, csv_file, df in runs:

        if args.x_axis == "progress":
            x = df["progress"]
        else:
            x = df["step"]

        plt.plot(
            x,
            df[args.metric],
            marker="o",
            linewidth=2,
            markersize=5,
            label=label,
        )

    if args.x_axis == "progress":
        plt.xlabel(
            "Training Progress (%)"
        )
        plt.xlim(
            0,
            100,
        )
    else:
        plt.xlabel(
            "Training Step"
        )

    metric_labels = {
        "f1": "F1 Score",
        "precision": "Precision",
        "recall": "Recall",
        "exact": "Exact Match",
    }

    plt.ylabel(
        metric_labels[args.metric]
    )

    if args.title:
        title = args.title
    else:
        title = (
            f"{metric_labels[args.metric]} "
            "During Training"
        )

    plt.title(title)

    plt.grid(
        True,
        alpha=0.3,
    )

    plt.legend()

    plt.tight_layout()

    output_path = Path(
        args.output
    )

    if output_path.parent != Path("."):
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    plt.savefig(
        output_path,
        dpi=args.dpi,
        bbox_inches="tight",
    )

    plt.close()

    print("")
    print("========================================")
    print("Checkpoint trend plot completed")
    print("========================================")
    print("")
    print(f"Metric: {args.metric}")
    print(f"X-axis: {args.x_axis}")
    print("")
    print("Runs:")

    for label, csv_file, df in runs:
        print(
            f"  {label}: "
            f"{len(df)} checkpoints, "
            f"step {int(df['step'].min())} "
            f"to {int(df['step'].max())}"
        )

    print("")
    print("Figure saved to:")
    print(f"  {output_path}")
    print("")


if __name__ == "__main__":
    main()
