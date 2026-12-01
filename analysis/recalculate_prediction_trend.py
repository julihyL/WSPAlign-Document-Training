#!/usr/bin/env python3

import argparse
import csv
import glob
import json
import os
import re

from transformers import AutoTokenizer

from utils import load_and_cache_examples
from squad_metrics import squad_evaluate


def extract_step(path):
    name = os.path.basename(path)

    match = re.fullmatch(
        r"predictions_(\d+)\.json",
        name,
    )

    if match is None:
        return None

    return int(match.group(1))


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prediction_dir",
        required=True,
        help=(
            "Directory containing predictions_500.json, "
            "predictions_1000.json, ..."
        ),
    )

    parser.add_argument(
        "--predict_file",
        default="data/pt_data/kftt_dev.json",
        help="Development/gold dataset.",
    )

    parser.add_argument(
        "--model_name_or_path",
        default="answerdotai/ModernBERT-base",
        help=(
            "Tokenizer source. This must match the tokenizer "
            "used during training."
        ),
    )

    parser.add_argument(
        "--output_csv",
        required=True,
        help="Output CSV path.",
    )

    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=384,
    )

    parser.add_argument(
        "--doc_stride",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--max_query_length",
        type=int,
        default=158,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    parser.add_argument(
        "--version_2_with_negative",
        action="store_true",
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Prepare the minimum arguments required by
    # load_and_cache_examples().
    # --------------------------------------------------------

    args.data_dir = args.prediction_dir
    args.model_type = "modernbert"
    args.overwrite_cache = False
    args.local_rank = -1

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        use_fast=False,
    )

    print("Loading development examples...")

    feature_reader = load_and_cache_examples(
        args,
        tokenizer,
        evaluate=True,
    )

    examples = feature_reader.load_examples()

    print(
        f"Loaded {len(examples)} development examples."
    )

    # --------------------------------------------------------
    # Find all saved prediction files.
    # --------------------------------------------------------

    prediction_files = glob.glob(
        os.path.join(
            args.prediction_dir,
            "predictions_*.json",
        )
    )

    prediction_files = [
        path
        for path in prediction_files
        if extract_step(path) is not None
    ]

    prediction_files.sort(
        key=extract_step
    )

    if not prediction_files:
        raise RuntimeError(
            "No predictions_<step>.json files were found."
        )

    print(
        f"Found {len(prediction_files)} prediction files."
    )

    # --------------------------------------------------------
    # Continue safely if this script is interrupted.
    # --------------------------------------------------------

    completed_steps = set()

    if os.path.exists(args.output_csv):
        with open(
            args.output_csv,
            "r",
            encoding="utf-8",
        ) as f:

            reader = csv.DictReader(f)

            for row in reader:
                completed_steps.add(
                    int(row["step"])
                )

    else:
        output_parent = os.path.dirname(
            args.output_csv
        )

        if output_parent:
            os.makedirs(
                output_parent,
                exist_ok=True,
            )

        with open(
            args.output_csv,
            "w",
            newline="",
            encoding="utf-8",
        ) as f:

            writer = csv.writer(f)

            writer.writerow(
                [
                    "step",
                    "exact",
                    "f1",
                    "precision",
                    "recall",
                ]
            )

    # --------------------------------------------------------
    # Recalculate metrics from saved predictions.
    # --------------------------------------------------------

    for path in prediction_files:
        step = extract_step(path)

        if step in completed_steps:
            print(
                f"Step {step}: already evaluated, skipping."
            )
            continue

        with open(
            path,
            "r",
            encoding="utf-8",
        ) as f:
            predictions = json.load(f)

        results = squad_evaluate(
            examples,
            predictions,
        )

        row = [
            step,
            results["exact"],
            results["f1"],
            results["precision"],
            results["recall"],
        ]

        with open(
            args.output_csv,
            "a",
            newline="",
            encoding="utf-8",
        ) as f:

            writer = csv.writer(f)
            writer.writerow(row)

        print(
            f"Step {step:>7} | "
            f"F1 {results['f1']:.4f} | "
            f"P {results['precision']:.4f} | "
            f"R {results['recall']:.4f}"
        )

    print("")
    print("Finished.")
    print(
        f"CSV saved to: {args.output_csv}"
    )


if __name__ == "__main__":
    main()
