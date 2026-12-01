#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PROJECT_DIR="wspalign"

EXPERIMENT_DIR="experiments"
OUTPUT_DIR="$EXPERIMENT_DIR/original_384_10pct_2gpu"
LOG_FILE="$EXPERIMENT_DIR/original_384_10pct_2gpu.log"

DATA_DIR="data/pt_data"
TRAIN_FILE="$DATA_DIR/train-6langs-10pct.json"
DEV_FILE="$DATA_DIR/kftt_dev.json"

MODEL_TYPE="xlm-roberta"
MODEL_NAME="xlm-roberta-base"

GPU_IDS="${GPU_IDS:-6,7}"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"

# 32 samples/GPU × 2 GPUs × 2 accumulation = 128
PER_GPU_BATCH_SIZE="${PER_GPU_BATCH_SIZE:-32}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}"

LEARNING_RATE="${LEARNING_RATE:-1e-6}"
NUM_EPOCHS="${NUM_EPOCHS:-5}"
WARMUP_STEPS="${WARMUP_STEPS:-2000}"
SAVE_STEPS="${SAVE_STEPS:-500}"
LOGGING_STEPS="${LOGGING_STEPS:-50}"

mkdir -p "$EXPERIMENT_DIR"
mkdir -p "$OUTPUT_DIR"

date
hostname

echo "============================================================"
echo "Original WSPAlign / XLM-R 384-token training"
echo "Output directory: $OUTPUT_DIR"
echo "Log file: $LOG_FILE"
echo "Training file: $TRAIN_FILE"
echo "Development file: $DEV_FILE"
echo "Physical GPUs: $GPU_IDS"
echo "Per-GPU batch size: $PER_GPU_BATCH_SIZE"
echo "Gradient accumulation steps: $GRADIENT_ACCUMULATION_STEPS"
echo "Effective batch size: $((PER_GPU_BATCH_SIZE * 2 * GRADIENT_ACCUMULATION_STEPS))"
echo "Number of epochs: $NUM_EPOCHS"
echo "Learning rate: $LEARNING_RATE"
echo "Warmup steps: $WARMUP_STEPS"
echo "============================================================"

if [[ ! -f "$TRAIN_FILE" ]]; then
    echo "ERROR: Training file not found: $TRAIN_FILE" >&2
    exit 1
fi

if [[ ! -f "$DEV_FILE" ]]; then
    echo "ERROR: Development file not found: $DEV_FILE" >&2
    exit 1
fi

python - <<'PY'
import torch

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable.")

print("CUDA available:", torch.cuda.is_available())
print("Visible GPU count:", torch.cuda.device_count())
print("PyTorch version:", torch.__version__)
print("PyTorch CUDA version:", torch.version.cuda)

for i in range(torch.cuda.device_count()):
    print(f"Logical cuda:{i}: {torch.cuda.get_device_name(i)}")

if torch.cuda.device_count() != 2:
    raise RuntimeError(
        f"Expected exactly 2 visible GPUs, found {torch.cuda.device_count()}."
    )
PY

python "$PROJECT_DIR/run_spanpred.py" \
  --model_type "$MODEL_TYPE" \
  --model_name_or_path "$MODEL_NAME" \
  --do_train \
  --do_eval \
  --train_file "$TRAIN_FILE" \
  --predict_file "$DEV_FILE" \
  --learning_rate "$LEARNING_RATE" \
  --per_gpu_train_batch_size "$PER_GPU_BATCH_SIZE" \
  --per_gpu_eval_batch_size 8 \
  --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
  --num_train_epochs "$NUM_EPOCHS" \
  --max_seq_length 384 \
  --max_query_length 158 \
  --max_answer_length 158 \
  --doc_stride 64 \
  --n_best_size 10 \
  --data_dir "$OUTPUT_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --overwrite_output_dir \
  --save_steps "$SAVE_STEPS" \
  --logging_steps "$LOGGING_STEPS" \
  --threads 4 \
  --version_2_with_negative \
  --warmup_steps "$WARMUP_STEPS" \
  2>&1 | tee "$LOG_FILE"
