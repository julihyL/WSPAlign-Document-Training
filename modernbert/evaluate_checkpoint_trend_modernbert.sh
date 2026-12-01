#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# General ModernBERT checkpoint trend evaluation
#
# Required launch parameters:
#
#   TRAIN_OUTPUT_DIR
#       Directory containing checkpoint-* folders.
#
#   EVAL_NAME
#       Name used for the evaluation output directory.
#
# Optional parameters:
#
#   GPU_ID
#   NUM_POINTS
#   DEV_FILE
#   MAX_SEQ_LENGTH
#   DOC_STRIDE
#   MAX_QUERY_LENGTH
#   MAX_ANSWER_LENGTH
#   EVAL_BATCH_SIZE
#
# Example:
#
# GPU_ID=5 \
# TRAIN_OUTPUT_DIR=experiments/modernbert_384_10pct_2gpu \
# EVAL_NAME=modernbert_384_10pct \
# bash evaluate_checkpoint_trend_modernbert.sh
# ============================================================


# ------------------------------------------------------------
# Project
# ------------------------------------------------------------

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PROJECT_DIR="wspalign"


# ------------------------------------------------------------
# Required experiment parameters
# ------------------------------------------------------------

if [[ -z "${TRAIN_OUTPUT_DIR:-}" ]]; then
    echo "ERROR: TRAIN_OUTPUT_DIR must be specified." >&2
    echo "" >&2
    echo "Example:" >&2
    echo "TRAIN_OUTPUT_DIR=experiments/modernbert_384_10pct_2gpu \\" >&2
    echo "EVAL_NAME=modernbert_384_10pct \\" >&2
    echo "bash evaluate_checkpoint_trend_modernbert.sh" >&2
    exit 1
fi

if [[ -z "${EVAL_NAME:-}" ]]; then
    echo "ERROR: EVAL_NAME must be specified." >&2
    echo "" >&2
    echo "Example:" >&2
    echo "TRAIN_OUTPUT_DIR=experiments/modernbert_384_10pct_2gpu \\" >&2
    echo "EVAL_NAME=modernbert_384_10pct \\" >&2
    echo "bash evaluate_checkpoint_trend_modernbert.sh" >&2
    exit 1
fi


# ------------------------------------------------------------
# Evaluation output
# ------------------------------------------------------------

EVAL_ROOT="experiments/${EVAL_NAME}_checkpoint_trend"
CSV_FILE="$EVAL_ROOT/checkpoint_metrics.csv"


# ------------------------------------------------------------
# Dataset
# ------------------------------------------------------------

DEV_FILE="${DEV_FILE:-data/pt_data/kftt_dev.json}"


# ------------------------------------------------------------
# ModernBERT configuration
# ------------------------------------------------------------

MODEL_TYPE="modernbert"

MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-384}"
DOC_STRIDE="${DOC_STRIDE:-64}"
MAX_QUERY_LENGTH="${MAX_QUERY_LENGTH:-158}"
MAX_ANSWER_LENGTH="${MAX_ANSWER_LENGTH:-158}"
N_BEST_SIZE="${N_BEST_SIZE:-10}"


# ------------------------------------------------------------
# Evaluation configuration
# ------------------------------------------------------------

GPU_ID="${GPU_ID:-5}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"

NUM_POINTS="${NUM_POINTS:-18}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-8}"


# ------------------------------------------------------------
# Validate input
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
# Create evaluation output
# ------------------------------------------------------------

mkdir -p "$EVAL_ROOT"


# ------------------------------------------------------------
# Print configuration
# ------------------------------------------------------------

date
hostname

echo ""
echo "============================================================"
echo "ModernBERT checkpoint trend evaluation"
echo "============================================================"
echo "Training checkpoints:"
echo "  $TRAIN_OUTPUT_DIR"
echo ""
echo "Evaluation name:"
echo "  $EVAL_NAME"
echo ""
echo "Evaluation output:"
echo "  $EVAL_ROOT"
echo ""
echo "CSV:"
echo "  $CSV_FILE"
echo ""
echo "Development file:"
echo "  $DEV_FILE"
echo ""
echo "Physical GPU:"
echo "  $GPU_ID"
echo ""
echo "Number of trend points:"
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
# Check CUDA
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
# Find checkpoint steps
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
    echo "ERROR: No checkpoint-* directories found in:" >&2
    echo "  $TRAIN_OUTPUT_DIR" >&2
    exit 1
fi

echo "Total checkpoints found: $TOTAL_CHECKPOINTS"


# ------------------------------------------------------------
# Select evenly spaced checkpoints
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
# Create CSV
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
    echo "  $CHECKPOINT"
    echo "============================================================"


    # Skip incomplete checkpoints.
    if [[ ! -f "$CHECKPOINT/model.safetensors" \
        && ! -f "$CHECKPOINT/pytorch_model.bin" ]]; then

        echo "WARNING: No model weights found."
        echo "Skipping checkpoint-$STEP."
        continue
    fi


    # Skip checkpoints already evaluated.
    if awk -F',' -v step="$STEP" \
        'NR > 1 && $1 == step {found=1} END {exit !found}' \
        "$CSV_FILE"; then

        echo "checkpoint-$STEP already exists in CSV."
        echo "Skipping."
        continue
    fi


    mkdir -p "$EVAL_DIR"

    START_TIME="$(date +%s)"


    # --------------------------------------------------------
    # Run evaluation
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
        --data_dir "$EVAL_ROOT" \
        --output_dir "$EVAL_DIR" \
        --overwrite_output_dir \
        --per_gpu_eval_batch_size "$EVAL_BATCH_SIZE" \
        --version_2_with_negative \
        2>&1 | tee "$LOG_FILE"


    END_TIME="$(date +%s)"
    ELAPSED_SECONDS=$((END_TIME - START_TIME))


    # --------------------------------------------------------
    # Extract metrics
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
        f"No Results line found for checkpoint-{step}"
    )

match = re.search(
    r"Results:\s*(\{.*\})",
    result_line,
)

if match is None:
    raise RuntimeError(
        f"Could not parse Results for checkpoint-{step}"
    )

results = ast.literal_eval(match.group(1))

required = [
    "exact",
    "f1",
    "precision",
    "recall",
]

missing = [
    metric
    for metric in required
    if metric not in results
]

if missing:
    raise RuntimeError(
        "Missing metrics: " + ", ".join(missing)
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
    f"Exact={row['exact']:.4f}, "
    f"F1={row['f1']:.4f}, "
    f"P={row['precision']:.4f}, "
    f"R={row['recall']:.4f}, "
    f"time={hours:02d}:{minutes:02d}:{seconds:02d}"
)
print("")

PY

done


# ------------------------------------------------------------
# Final summary
# ------------------------------------------------------------

echo ""
echo "============================================================"
echo "Evaluation completed"
echo "CSV:"
echo "  $CSV_FILE"
echo "============================================================"
echo ""

{
    head -n 1 "$CSV_FILE"

    tail -n +2 "$CSV_FILE" \
        | sort -t',' -k1,1n
}
