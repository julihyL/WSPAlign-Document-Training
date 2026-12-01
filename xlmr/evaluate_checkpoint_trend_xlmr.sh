#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# XLM-R checkpoint trend evaluation
#
# This script:
#   1. Finds all checkpoint-* directories in a training run.
#   2. Samples checkpoints evenly across the training trajectory.
#   3. Evaluates each selected checkpoint on the development set.
#   4. Extracts Exact Match, F1, Precision, and Recall.
#   5. Saves the metrics to a CSV file.
#
# The training directory and evaluation output name can be
# customized when launching the script.
# ============================================================


# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

# Always run from the directory containing this script.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PROJECT_DIR="wspalign"

# Directory containing checkpoint-* folders.
#
# Override this when launching the script, for example:
#
# TRAIN_OUTPUT_DIR=experiments/original_384_10pct_2gpu \
# bash evaluate_checkpoint_trend_xlmr.sh
#
TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-experiments/original_384_10pct_2gpu}"


# ------------------------------------------------------------
# Evaluation output
# ------------------------------------------------------------

# Get the training run name automatically.
TRAIN_RUN_NAME="$(basename "$TRAIN_OUTPUT_DIR")"

# By default, create an output name based on the training run.
#
# Example:
#
# TRAIN_OUTPUT_DIR:
# experiments/original_384_10pct_2gpu
#
# Default evaluation directory:
# experiments/xlmr_original_384_10pct_2gpu_checkpoint_trend
#
# You can override EVAL_NAME when launching the script.
#
# Example:
#
# EVAL_NAME=xlmr_384_10pct
#
EVAL_NAME="${EVAL_NAME:-xlmr_${TRAIN_RUN_NAME}}"

EVAL_ROOT="experiments/${EVAL_NAME}_checkpoint_trend"
CSV_FILE="$EVAL_ROOT/checkpoint_metrics.csv"


# ------------------------------------------------------------
# Dataset
# ------------------------------------------------------------

DATA_DIR="data/pt_data"
DEV_FILE="${DEV_FILE:-$DATA_DIR/kftt_dev.json}"


# ------------------------------------------------------------
# Model configuration
# ------------------------------------------------------------

MODEL_TYPE="xlm-roberta"

MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-384}"
DOC_STRIDE="${DOC_STRIDE:-64}"
MAX_QUERY_LENGTH="${MAX_QUERY_LENGTH:-158}"
MAX_ANSWER_LENGTH="${MAX_ANSWER_LENGTH:-158}"
N_BEST_SIZE="${N_BEST_SIZE:-10}"


# ------------------------------------------------------------
# Evaluation configuration
# ------------------------------------------------------------

# Physical GPU used for evaluation.
#
# Example:
#
# GPU_ID=7 bash evaluate_checkpoint_trend_xlmr.sh
#
GPU_ID="${GPU_ID:-7}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"

# Maximum number of checkpoints to evaluate.
#
# If fewer checkpoints exist, all of them will be evaluated.
NUM_POINTS="${NUM_POINTS:-18}"

# Evaluation batch size.
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-8}"


# ------------------------------------------------------------
# Create output directory
# ------------------------------------------------------------

mkdir -p "$EVAL_ROOT"


# ------------------------------------------------------------
# Print configuration
# ------------------------------------------------------------

date
hostname

echo ""
echo "============================================================"
echo "XLM-R checkpoint trend evaluation"
echo "============================================================"
echo "Training output directory:"
echo "  $TRAIN_OUTPUT_DIR"
echo ""
echo "Evaluation name:"
echo "  $EVAL_NAME"
echo ""
echo "Evaluation output directory:"
echo "  $EVAL_ROOT"
echo ""
echo "CSV output:"
echo "  $CSV_FILE"
echo ""
echo "Development file:"
echo "  $DEV_FILE"
echo ""
echo "Physical GPU:"
echo "  $GPU_ID"
echo ""
echo "Maximum selected checkpoints:"
echo "  $NUM_POINTS"
echo ""
echo "Maximum sequence length:"
echo "  $MAX_SEQ_LENGTH"
echo ""
echo "Document stride:"
echo "  $DOC_STRIDE"
echo ""
echo "Evaluation batch size:"
echo "  $EVAL_BATCH_SIZE"
echo "============================================================"
echo ""


# ------------------------------------------------------------
# Validate required files and directories
# ------------------------------------------------------------

if [[ ! -f "$PROJECT_DIR/run_spanpred.py" ]]; then
    echo "ERROR: run_spanpred.py not found:" >&2
    echo "  $PROJECT_DIR/run_spanpred.py" >&2
    exit 1
fi

if [[ ! -d "$TRAIN_OUTPUT_DIR" ]]; then
    echo "ERROR: Training output directory not found:" >&2
    echo "  $TRAIN_OUTPUT_DIR" >&2
    exit 1
fi

if [[ ! -f "$DEV_FILE" ]]; then
    echo "ERROR: Development file not found:" >&2
    echo "  $DEV_FILE" >&2
    exit 1
fi


# ------------------------------------------------------------
# Confirm CUDA availability
# ------------------------------------------------------------

python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is unavailable. Refusing to evaluate on CPU."
    )

gpu_count = torch.cuda.device_count()

print("CUDA available:", torch.cuda.is_available())
print("Visible GPU count:", gpu_count)
print("PyTorch CUDA version:", torch.version.cuda)

for index in range(gpu_count):
    print(
        f"Logical cuda:{index}: "
        f"{torch.cuda.get_device_name(index)}"
    )

if gpu_count != 1:
    raise RuntimeError(
        f"Expected exactly 1 visible GPU, but found {gpu_count}."
    )
PY


# ------------------------------------------------------------
# Find all checkpoints
# ------------------------------------------------------------

mapfile -t ALL_STEPS < <(
    find "$TRAIN_OUTPUT_DIR" \
        -maxdepth 1 \
        -type d \
        -name 'checkpoint-*' \
        -printf '%f\n' \
        | sed 's/^checkpoint-//' \
        | grep -E '^[0-9]+$' \
        | sort -n
)

TOTAL_CHECKPOINTS="${#ALL_STEPS[@]}"

if [[ "$TOTAL_CHECKPOINTS" -eq 0 ]]; then
    echo "ERROR: No checkpoint-* directories were found." >&2
    exit 1
fi

echo ""
echo "Total checkpoints found: $TOTAL_CHECKPOINTS"


# ------------------------------------------------------------
# Select checkpoints evenly across training
# ------------------------------------------------------------

mapfile -t SELECTED_STEPS < <(
    python - "$NUM_POINTS" "${ALL_STEPS[@]}" <<'PY'
import sys

num_points = int(sys.argv[1])
steps = [int(x) for x in sys.argv[2:]]

if not steps:
    raise SystemExit(1)

if num_points <= 1:
    selected = [steps[-1]]

elif len(steps) <= num_points:
    selected = steps

else:
    indices = [
        round(
            i * (len(steps) - 1) / (num_points - 1)
        )
        for i in range(num_points)
    ]

    selected = []
    seen = set()

    for index in indices:
        if index not in seen:
            selected.append(steps[index])
            seen.add(index)

    # Always include the final checkpoint.
    if selected[-1] != steps[-1]:
        selected.append(steps[-1])

for step in selected:
    print(step)
PY
)

echo "Selected checkpoints: ${#SELECTED_STEPS[@]}"
echo ""

printf '%s\n' "${SELECTED_STEPS[@]}" \
    | sed 's/^/  checkpoint-/'

echo ""


# ------------------------------------------------------------
# Create CSV file
# ------------------------------------------------------------

if [[ ! -f "$CSV_FILE" ]]; then
    echo "step,exact,f1,precision,recall" > "$CSV_FILE"
fi


# ------------------------------------------------------------
# Evaluate checkpoints
# ------------------------------------------------------------

for STEP in "${SELECTED_STEPS[@]}"; do

    CHECKPOINT="$TRAIN_OUTPUT_DIR/checkpoint-$STEP"
    EVAL_DIR="$EVAL_ROOT/checkpoint-$STEP"
    LOG_FILE="$EVAL_ROOT/checkpoint-$STEP.log"

    echo ""
    echo "============================================================"
    echo "Evaluating checkpoint-$STEP"
    echo "Checkpoint:"
    echo "  $CHECKPOINT"
    echo "============================================================"

    # --------------------------------------------------------
    # Check whether model weights exist
    # --------------------------------------------------------

    if [[ ! -f "$CHECKPOINT/model.safetensors" \
        && ! -f "$CHECKPOINT/pytorch_model.bin" ]]; then

        echo "WARNING: Model weights not found."
        echo "Skipping checkpoint-$STEP."
        continue
    fi


    # --------------------------------------------------------
    # Skip checkpoints already evaluated
    # --------------------------------------------------------

    if awk -F',' -v step="$STEP" \
        'NR > 1 && $1 == step {found=1} END {exit !found}' \
        "$CSV_FILE"; then

        echo "checkpoint-$STEP is already present in:"
        echo "  $CSV_FILE"
        echo "Skipping evaluation."

        continue
    fi


    # --------------------------------------------------------
    # Create checkpoint-specific evaluation directory
    # --------------------------------------------------------

    mkdir -p "$EVAL_DIR"

    START_TIME="$(date +%s)"


    # --------------------------------------------------------
    # Run XLM-R evaluation
    # --------------------------------------------------------

    python "$PROJECT_DIR/run_spanpred.py" \
        --model_type "$MODEL_TYPE" \
        --model_name_or_path "$CHECKPOINT" \
        --do_eval \
        --predict_file "$DEV_FILE" \
        --max_seq_length "$MAX_SEQ_LENGTH" \
        --max_query_length "$MAX_QUERY_LENGTH" \
        --max_answer_length "$MAX_ANSWER_LENGTH" \
        --doc_stride "$DOC_STRIDE" \
        --n_best_size "$N_BEST_SIZE" \
        --data_dir "$TRAIN_OUTPUT_DIR" \
        --output_dir "$EVAL_DIR" \
        --overwrite_output_dir \
        --per_gpu_eval_batch_size "$EVAL_BATCH_SIZE" \
        --version_2_with_negative \
        2>&1 | tee "$LOG_FILE"

    END_TIME="$(date +%s)"
    ELAPSED_SECONDS=$((END_TIME - START_TIME))


    # --------------------------------------------------------
    # Extract evaluation metrics
    # --------------------------------------------------------

    python - \
        "$STEP" \
        "$LOG_FILE" \
        "$CSV_FILE" \
        "$ELAPSED_SECONDS" <<'PY'

import ast
import csv
import re
import sys

step = int(sys.argv[1])
log_file = sys.argv[2]
csv_file = sys.argv[3]
elapsed_seconds = int(sys.argv[4])

result_line = None

with open(
    log_file,
    "r",
    encoding="utf-8",
    errors="replace",
) as f:
    for line in f:
        if "Results:" in line:
            result_line = line

if result_line is None:
    raise RuntimeError(
        f"No Results line was found for checkpoint-{step}"
    )

match = re.search(
    r"Results:\s*(\{.*\})",
    result_line,
)

if match is None:
    raise RuntimeError(
        f"Could not parse Results for checkpoint-{step}"
    )

results = ast.literal_eval(
    match.group(1)
)

row = {
    "step": step,
    "exact": results["exact"],
    "f1": results["f1"],
    "precision": results["precision"],
    "recall": results["recall"],
}

with open(
    csv_file,
    "a",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "step",
            "exact",
            "f1",
            "precision",
            "recall",
        ],
    )

    writer.writerow(row)

hours = elapsed_seconds // 3600
minutes = (elapsed_seconds % 3600) // 60
seconds = elapsed_seconds % 60

print("")
print(
    f"checkpoint-{step}: "
    f"F1={row['f1']:.4f}, "
    f"P={row['precision']:.4f}, "
    f"R={row['recall']:.4f}, "
    f"time={hours:02d}:{minutes:02d}:{seconds:02d}"
)
print("")

PY

done


# ------------------------------------------------------------
# Print final results
# ------------------------------------------------------------

echo ""
echo "============================================================"
echo "XLM-R checkpoint trend evaluation completed."
echo ""
echo "CSV file:"
echo "  $CSV_FILE"
echo "============================================================"
echo ""

echo "Final metrics:"
echo ""

{
    head -n 1 "$CSV_FILE"

    tail -n +2 "$CSV_FILE" \
        | sort -t',' -k1,1n
}
