#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# Always run from the directory containing this script
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PROJECT_DIR="wspalign"

# ============================================================
# Experiment
# ============================================================

EXPERIMENT_DIR="experiments"
OUTPUT_DIR="$EXPERIMENT_DIR/xlmr_384_full_1epoch_2gpu"
LOG_FILE="$EXPERIMENT_DIR/xlmr_384_full_1epoch_2gpu.log"

# ============================================================
# Dataset
#
# The full training dataset is stored in the ModernBERT project.
# We read the same file directly instead of making another copy.
# ============================================================

TRAIN_FILE="/data/hualuo/WSPAlign_ModernBert/data/pt_data/train-6langs.json"
DEV_FILE="/data/hualuo/WSPAlign_original/data/pt_data/kftt_dev.json"

# ============================================================
# Model
# ============================================================

MODEL_TYPE="xlm-roberta"
BASE_MODEL="xlm-roberta-base"

# ============================================================
# GPUs
#
# Default physical GPUs: 2 and 3
#
# Can be overridden, e.g.:
# GPU_IDS=4,5 bash pretrain_xlmr_384_full_1epoch.sh
# ============================================================

GPU_IDS="${GPU_IDS:-2,3}"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"

# ============================================================
# Training configuration
#
# 64 samples/GPU × 2 GPUs × 1 accumulation = 128
# ============================================================

NUM_EPOCHS="${NUM_EPOCHS:-1}"

PER_GPU_BATCH_SIZE="${PER_GPU_BATCH_SIZE:-32}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"

LEARNING_RATE="${LEARNING_RATE:-1e-6}"

# ============================================================
# Sequence configuration
#
# Same sequence settings as original WSPAlign:
# max_seq_length = 384
# doc_stride     = 64
# ============================================================

MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-384}"
MAX_QUERY_LENGTH="${MAX_QUERY_LENGTH:-158}"
MAX_ANSWER_LENGTH="${MAX_ANSWER_LENGTH:-158}"
DOC_STRIDE="${DOC_STRIDE:-64}"

# ============================================================
# Logging / checkpoints / warmup
# ============================================================

WARMUP_STEPS="${WARMUP_STEPS:-2000}"
SAVE_STEPS="${SAVE_STEPS:-500}"
LOGGING_STEPS="${LOGGING_STEPS:-50}"

# ============================================================
# Create directories
# ============================================================

mkdir -p "$EXPERIMENT_DIR"
mkdir -p "$OUTPUT_DIR"

# ============================================================
# Check dataset files
# ============================================================

if [[ ! -f "$TRAIN_FILE" ]]; then
    echo "ERROR: Training file not found:"
    echo "  $TRAIN_FILE"
    exit 1
fi

if [[ ! -f "$DEV_FILE" ]]; then
    echo "ERROR: Development file not found:"
    echo "  $DEV_FILE"
    exit 1
fi

# ============================================================
# Print configuration
# ============================================================

date
hostname

echo "============================================================"
echo "XLM-R 384-token FULL-DATASET training"
echo "============================================================"
echo "Repository directory: $SCRIPT_DIR"
echo "Output directory: $OUTPUT_DIR"
echo "Log file: $LOG_FILE"
echo ""
echo "Training file: $TRAIN_FILE"
echo "Development file: $DEV_FILE"
echo ""
echo "Model type: $MODEL_TYPE"
echo "Base model: $BASE_MODEL"
echo ""
echo "Physical GPUs: $GPU_IDS"
echo ""
echo "Number of epochs: $NUM_EPOCHS"
echo "Maximum sequence length: $MAX_SEQ_LENGTH"
echo "Maximum query length: $MAX_QUERY_LENGTH"
echo "Maximum answer length: $MAX_ANSWER_LENGTH"
echo "Document stride: $DOC_STRIDE"
echo ""
echo "Per-GPU batch size: $PER_GPU_BATCH_SIZE"
echo "Gradient accumulation steps: $GRADIENT_ACCUMULATION_STEPS"
echo "Effective batch size: $((PER_GPU_BATCH_SIZE * 2 * GRADIENT_ACCUMULATION_STEPS))"
echo ""
echo "Learning rate: $LEARNING_RATE"
echo "Warmup steps: $WARMUP_STEPS"
echo "Checkpoint interval: $SAVE_STEPS"
echo "Logging interval: $LOGGING_STEPS"
echo "============================================================"

# ============================================================
# Confirm CUDA configuration
#
# CUDA_VISIBLE_DEVICES=2,3 means:
# logical cuda:0 -> physical GPU 2
# logical cuda:1 -> physical GPU 3
# ============================================================

python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is unavailable. Refusing to run training on CPU."
    )

gpu_count = torch.cuda.device_count()

print()
print("============================================================")
print("CUDA CHECK")
print("============================================================")
print("CUDA available:", torch.cuda.is_available())
print("Visible GPU count:", gpu_count)
print("PyTorch version:", torch.__version__)
print("PyTorch CUDA version:", torch.version.cuda)

for index in range(gpu_count):
    print(
        f"Logical cuda:{index}: "
        f"{torch.cuda.get_device_name(index)}"
    )

if gpu_count != 2:
    raise RuntimeError(
        f"Expected exactly 2 visible GPUs, but found {gpu_count}."
    )

print("Two GPUs detected successfully.")
print("============================================================")
print()
PY

# ============================================================
# Find newest complete checkpoint
#
# If training was interrupted, resume from the latest complete
# checkpoint in THIS experiment directory only.
# ============================================================

LATEST_CHECKPOINT=""

while IFS= read -r CHECKPOINT; do

    if [[ -f "$CHECKPOINT/config.json" \
       && -f "$CHECKPOINT/optimizer.pt" \
       && -f "$CHECKPOINT/scheduler.pt" \
       && ( -f "$CHECKPOINT/model.safetensors" \
         || -f "$CHECKPOINT/pytorch_model.bin" ) ]]; then

        LATEST_CHECKPOINT="$CHECKPOINT"
        break
    fi

done < <(
    find "$OUTPUT_DIR" \
        -maxdepth 1 \
        -type d \
        -name 'checkpoint-*' \
    | sort -Vr
)

if [[ -n "$LATEST_CHECKPOINT" ]]; then

    MODEL_SOURCE="$LATEST_CHECKPOINT"

    echo "Complete checkpoint found."
    echo "Resuming from:"
    echo "  $MODEL_SOURCE"

else

    MODEL_SOURCE="$BASE_MODEL"

    echo "No complete checkpoint was found."
    echo "Starting from base model:"
    echo "  $MODEL_SOURCE"

fi

# ============================================================
# Write run configuration to log
# ============================================================

{
    echo ""
    echo "============================================================"
    echo "Run started: $(date)"
    echo "============================================================"
    echo "Model source: $MODEL_SOURCE"
    echo "Physical GPUs: $GPU_IDS"
    echo "Training file: $TRAIN_FILE"
    echo "Development file: $DEV_FILE"
    echo "Number of epochs: $NUM_EPOCHS"
    echo "Maximum sequence length: $MAX_SEQ_LENGTH"
    echo "Maximum query length: $MAX_QUERY_LENGTH"
    echo "Maximum answer length: $MAX_ANSWER_LENGTH"
    echo "Document stride: $DOC_STRIDE"
    echo "Per-GPU batch size: $PER_GPU_BATCH_SIZE"
    echo "Gradient accumulation steps: $GRADIENT_ACCUMULATION_STEPS"
    echo "Effective batch size: $((PER_GPU_BATCH_SIZE * 2 * GRADIENT_ACCUMULATION_STEPS))"
    echo "Learning rate: $LEARNING_RATE"
    echo "Warmup steps: $WARMUP_STEPS"
    echo "Checkpoint interval: $SAVE_STEPS"
    echo "Logging interval: $LOGGING_STEPS"
    echo "============================================================"
} | tee -a "$LOG_FILE"

# ============================================================
# Training
# ============================================================

python "$PROJECT_DIR/run_spanpred.py" \
    --model_type "$MODEL_TYPE" \
    --model_name_or_path "$MODEL_SOURCE" \
    --do_train \
    --do_eval \
    --train_file "$TRAIN_FILE" \
    --predict_file "$DEV_FILE" \
    --learning_rate "$LEARNING_RATE" \
    --per_gpu_train_batch_size "$PER_GPU_BATCH_SIZE" \
    --per_gpu_eval_batch_size 8 \
    --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
    --num_train_epochs "$NUM_EPOCHS" \
    --max_seq_length "$MAX_SEQ_LENGTH" \
    --max_query_length "$MAX_QUERY_LENGTH" \
    --max_answer_length "$MAX_ANSWER_LENGTH" \
    --doc_stride "$DOC_STRIDE" \
    --n_best_size 10 \
    --data_dir "$OUTPUT_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --overwrite_output_dir \
    --save_steps "$SAVE_STEPS" \
    --logging_steps "$LOGGING_STEPS" \
    --threads 4 \
    --version_2_with_negative \
    --warmup_steps "$WARMUP_STEPS" \
    2>&1 | tee -a "$LOG_FILE"
