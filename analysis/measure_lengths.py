import argparse
import random

import ijson
from transformers import AutoTokenizer


THRESHOLDS = (158, 384, 512, 1024, 2048)


def percentile(values, percentage):
    sorted_values = sorted(values)
    index = round((len(sorted_values) - 1) * percentage / 100)
    return sorted_values[index]


def print_length_summary(label, values):
    print(
        f"{label}: "
        f"P50={percentile(values, 50)}, "
        f"P90={percentile(values, 90)}, "
        f"P95={percentile(values, 95)}, "
        f"P99={percentile(values, 99)}, "
        f"sample_max={max(values)}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Measure source and target token lengths in a SQuAD-format dataset."
    )
    parser.add_argument(
        "data_path",
        help="Path to the SQuAD-format JSON file.",
    )
    parser.add_argument(
        "tokenizer_path",
        help="Model name or local path to the tokenizer used for training.",
    )
    parser.add_argument(
        "--max-query-length",
        type=int,
        default=158,
        help="Current query limit used to report the truncation rate.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=100_000,
        help="Number of examples used to estimate percentiles.",
    )
    args = parser.parse_args()

    if args.sample_size < 1:
        parser.error("--sample-size must be at least 1")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    special_token_count = tokenizer.num_special_tokens_to_add(pair=True)

    rng = random.Random(42)
    length_samples = []

    example_count = 0
    query_truncated_count = 0

    source_over = {threshold: 0 for threshold in THRESHOLDS}
    target_over = {threshold: 0 for threshold in THRESHOLDS}
    combined_over = {threshold: 0 for threshold in THRESHOLDS}

    print(f"Dataset: {args.data_path}", flush=True)
    print(f"Tokenizer: {args.tokenizer_path}", flush=True)
    print("Starting length analysis...", flush=True)

    with open(args.data_path, "rb") as data_file:
        paragraphs = ijson.items(
            data_file,
            "data.item.paragraphs.item",
        )

        for paragraph in paragraphs:
            target_length = len(
                tokenizer.encode(
                    paragraph["context"],
                    add_special_tokens=False,
                )
            )

            for qa in paragraph["qas"]:
                source_length = len(
                    tokenizer.encode(
                        qa["question"],
                        add_special_tokens=False,
                    )
                )

                combined_length = (
                    source_length
                    + target_length
                    + special_token_count
                )

                example_count += 1
                query_truncated_count += (
                    source_length > args.max_query_length
                )

                for threshold in THRESHOLDS:
                    source_over[threshold] += (
                        source_length > threshold
                    )
                    target_over[threshold] += (
                        target_length > threshold
                    )
                    combined_over[threshold] += (
                        combined_length > threshold
                    )

                lengths = (
                    source_length,
                    target_length,
                    combined_length,
                )

                if len(length_samples) < args.sample_size:
                    length_samples.append(lengths)
                else:
                    index = rng.randrange(example_count)
                    if index < args.sample_size:
                        length_samples[index] = lengths

                if example_count % 100_000 == 0:
                    print(
                        f"Processed {example_count:,} examples...",
                        flush=True,
                    )

    if example_count == 0:
        raise ValueError(
            "No QA examples were found. Check the JSON structure."
        )

    print("\n=== Dataset summary ===")
    print(f"Total QA examples: {example_count:,}")
    print(f"Special tokens per input pair: {special_token_count}")
    print(
        f"Source texts longer than the current "
        f"max_query_length ({args.max_query_length}): "
        f"{query_truncated_count / example_count:.2%}"
    )

    print("\n=== Token-length percentiles ===")
    print(
        f"Estimated from a random sample of "
        f"{len(length_samples):,} QA examples."
    )

    print_length_summary(
        "Source (query)",
        [lengths[0] for lengths in length_samples],
    )
    print_length_summary(
        "Target (context)",
        [lengths[1] for lengths in length_samples],
    )
    print_length_summary(
        "Combined input",
        [lengths[2] for lengths in length_samples],
    )

    print("\n=== Percentage exceeding each threshold ===")
    print(
        "Threshold | Source (query) | Target (context) | "
        "Combined input"
    )

    for threshold in THRESHOLDS:
        source_percentage = (
            source_over[threshold] / example_count
        )
        target_percentage = (
            target_over[threshold] / example_count
        )
        combined_percentage = (
            combined_over[threshold] / example_count
        )

        print(
            f"{threshold:>9} | "
            f"{source_percentage:>14.2%} | "
            f"{target_percentage:>16.2%} | "
            f"{combined_percentage:>14.2%}"
        )

    print(
        "\nLengths are measured before query truncation "
        "and target-window splitting."
    )
    print(
        "Threshold percentages are exact for the full dataset; "
        "percentiles are sample estimates."
    )


if __name__ == "__main__":
    main()