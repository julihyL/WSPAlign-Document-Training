#!/usr/bin/env bash

set -euo pipefail

# Always run from the directory containing this script.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ============================================================
# Parameters that can be overridden from the command line
# ============================================================

# Available models:
#   modernbert
#   mmbert
MODEL="${MODEL:-modernbert}"

# Optional initialization model.
# Leave empty to start from the original pretrained model.
# Set this to a previously fine-tuned model directory to continue
# training its model weights with a new optimizer/scheduler.
INIT_MODEL="${INIT_MODEL:-}"

# Example: GPU_IDS=0,1
GPU_IDS="${GPU_IDS:-0,1}"

LEARNING_RATE="${LEARNING_RATE:-5e-5}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"
WARMUP_STEPS="${WARMUP_STEPS:-0}"

PER_GPU_BATCH_SIZE="${PER_GPU_BATCH_SIZE:-4}"
PER_GPU_EVAL_BATCH_SIZE="${PER_GPU_EVAL_BATCH_SIZE:-8}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-16}"

MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-384}"
MAX_QUERY_LENGTH="${MAX_QUERY_LENGTH:-158}"
MAX_ANSWER_LENGTH="${MAX_ANSWER_LENGTH:-158}"
DOC_STRIDE="${DOC_STRIDE:-64}"

LOGGING_STEPS="${LOGGING_STEPS:-4000}"
SAVE_STEPS="${SAVE_STEPS:-4000}"
SEED="${SEED:-42}"

PROJECT_DIR="${PROJECT_DIR:-wspalign}"
DATA_DIR="${DATA_DIR:-data/pt_data}"
TRAIN_FILE="${TRAIN_FILE:-$DATA_DIR/train-6langs.json}"
DEV_FILE="${DEV_FILE:-$DATA_DIR/kftt_dev.json}"

# ============================================================
# Select model
# ============================================================

case "$MODEL" in
    modernbert)
        BASE_MODEL="answerdotai/ModernBERT-base"
        MODEL_TYPE="modernbert"
        ;;
    mmbert)
        BASE_MODEL="jhu-clsp/mmBERT-base"

        # mmBERT uses the ModernBERT-compatible model type
        # in the current run_spanpred.py implementation.
        MODEL_TYPE="modernbert"
        ;;
    *)
        echo "ERROR: MODEL must be modernbert or mmbert." >&2
        exit 1
        ;;
esac

# ============================================================
# Optionally initialize from a previously fine-tuned model
# ============================================================

if [[ -n "$INIT_MODEL" ]]; then
    if [[ ! -d "$INIT_MODEL" ]]; then
        echo "ERROR: INIT_MODEL directory does not exist:" >&2
        echo "  $INIT_MODEL" >&2
        exit 1
    fi

    BASE_MODEL="$INIT_MODEL"
fi

# ============================================================
# Construct experiment name and paths
# ============================================================

# Convert 5e-5 to 5e_5 for directory names.
LR_TAG="${LEARNING_RATE//-/_}"

DEFAULT_RUN_NAME="${MODEL}_${MAX_SEQ_LENGTH}_full_${NUM_EPOCHS}epoch_lr${LR_TAG}"
RUN_NAME="${RUN_NAME:-$DEFAULT_RUN_NAME}"

EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-experiments}"
LOG_ROOT="${LOG_ROOT:-logs}"
TENSORBOARD_ROOT="${TENSORBOARD_ROOT:-runs}"
CACHE_ROOT="${CACHE_ROOT:-cache}"

OUTPUT_DIR="$EXPERIMENT_ROOT/$RUN_NAME"
LOG_FILE="$LOG_ROOT/$RUN_NAME.log"
TENSORBOARD_DIR="$TENSORBOARD_ROOT/$RUN_NAME"
CACHE_DIR="$CACHE_ROOT/$RUN_NAME"

export CUDA_VISIBLE_DEVICES="$GPU_IDS"

# ============================================================
# Validate files and output directory
# ============================================================

if [[ ! -f "$PROJECT_DIR/run_spanpred.py" ]]; then
    echo "ERROR: File not found: $PROJECT_DIR/run_spanpred.py" >&2
    exit 1
fi

if [[ ! -f "$TRAIN_FILE" ]]; then
    echo "ERROR: Training file not found: $TRAIN_FILE" >&2
    exit 1
fi

if [[ ! -f "$DEV_FILE" ]]; then
    echo "ERROR: Development file not found: $DEV_FILE" >&2
    exit 1
fi

# Allow resuming only when INIT_MODEL points to a checkpoint
# inside the same experiment output directory.
RESUMING=false

if [[ -n "$INIT_MODEL" && "$INIT_MODEL" == "$OUTPUT_DIR"/checkpoint-* ]]; then
    RESUMING=true
fi

if [[ -d "$OUTPUT_DIR" ]] &&
   [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]] &&
   [[ "$RESUMING" != true ]]; then
    echo "ERROR: Output directory is not empty:" >&2
    echo "  $OUTPUT_DIR" >&2
    exit 1
fi

mkdir -p \
    "$OUTPUT_DIR" \
    "$LOG_ROOT" \
    "$TENSORBOARD_DIR" \
    "$CACHE_DIR"

# ============================================================
# Check GPUs
# ============================================================

python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable. Training will not start.")

gpu_count = torch.cuda.device_count()

print("CUDA available:", torch.cuda.is_available())
print("Visible GPU count:", gpu_count)
print("PyTorch CUDA version:", torch.version.cuda)

for index in range(gpu_count):
    print(f"Logical cuda:{index}: {torch.cuda.get_device_name(index)}")

if gpu_count != 2:
    raise RuntimeError(
        f"Expected exactly 2 visible GPUs, but found {gpu_count}."
    )
PY

# ============================================================
# Print configuration
# ============================================================

{
    echo "============================================================"
    echo "Run started: $(date)"
    echo "Host: $(hostname)"
    echo "Run name: $RUN_NAME"
    echo "Model label: $MODEL"
    echo "Initialization model: $BASE_MODEL"
    echo "Model type: $MODEL_TYPE"
    echo "Physical GPUs: $GPU_IDS"
    echo "Learning rate: $LEARNING_RATE"
    echo "Warmup steps: $WARMUP_STEPS"
    echo "Epochs in this stage: $NUM_EPOCHS"
    echo "Maximum sequence length: $MAX_SEQ_LENGTH"
    echo "Maximum query length: $MAX_QUERY_LENGTH"
    echo "Maximum answer length: $MAX_ANSWER_LENGTH"
    echo "Document stride: $DOC_STRIDE"
    echo "Per-GPU batch size: $PER_GPU_BATCH_SIZE"
    echo "Per-GPU evaluation batch size: $PER_GPU_EVAL_BATCH_SIZE"
    echo "Gradient accumulation: $GRADIENT_ACCUMULATION_STEPS"
    echo "Effective batch size:"
    echo "  $((PER_GPU_BATCH_SIZE * 2 * GRADIENT_ACCUMULATION_STEPS))"
    echo "Logging steps: $LOGGING_STEPS"
    echo "Save steps: $SAVE_STEPS"
    echo "Training file: $TRAIN_FILE"
    echo "Development file: $DEV_FILE"
    echo "Output directory: $OUTPUT_DIR"
    echo "TensorBoard directory: $TENSORBOARD_DIR"
    echo "Cache directory: $CACHE_DIR"
    echo "============================================================"
} | tee "$LOG_FILE"

# ============================================================
# Run one experiment
# ============================================================

python "$PROJECT_DIR/run_spanpred.py" \
    --model_type "$MODEL_TYPE" \
    --model_name_or_path "$BASE_MODEL" \
    --do_train \
    --do_eval \
    --evaluate_during_training \
    --train_file "$TRAIN_FILE" \
    --predict_file "$DEV_FILE" \
    --learning_rate "$LEARNING_RATE" \
    --warmup_steps "$WARMUP_STEPS" \
    --num_train_epochs "$NUM_EPOCHS" \
    --per_gpu_train_batch_size "$PER_GPU_BATCH_SIZE" \
    --per_gpu_eval_batch_size "$PER_GPU_EVAL_BATCH_SIZE" \
    --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
    --max_seq_length "$MAX_SEQ_LENGTH" \
    --max_query_length "$MAX_QUERY_LENGTH" \
    --max_answer_length "$MAX_ANSWER_LENGTH" \
    --doc_stride "$DOC_STRIDE" \
    --n_best_size 10 \
    --logging_steps "$LOGGING_STEPS" \
    --save_steps "$SAVE_STEPS" \
    --seed "$SEED" \
    --threads 4 \
    --version_2_with_negative \
    --data_dir "$CACHE_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --log_dir "$TENSORBOARD_DIR" \
    2>&1 | tee -a "$LOG_FILE"

echo "Experiment completed: $RUN_NAME" | tee -a "$LOG_FILE"
echo "Finished: $(date)" | tee -a "$LOG_FILE"