#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
INIT_MODEL="${INIT_MODEL:-JulianaLuo/WSPAlign-mmBERT-384-1epoch-lr3e-6}"
TOKENIZER="${TOKENIZER:-jhu-clsp/mmBERT-base}"
TRAIN_FILE="${TRAIN_FILE:-data/kftt_document_qa_2048_overlap1_checked/train.json}"
GPU_IDS="${GPU_IDS:-0,1}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-2048}"
MAX_QUERY_LENGTH="${MAX_QUERY_LENGTH:-1200}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"
MAX_STEPS="${MAX_STEPS:--1}"
LEARNING_RATE="${LEARNING_RATE:-3e-6}"
PER_GPU_BATCH_SIZE="${PER_GPU_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
SAVE_STEPS="${SAVE_STEPS:-500}"
LOGGING_STEPS="${LOGGING_STEPS:-25}"
RUN_NAME="${RUN_NAME:-mmbert_kftt_document_${MAX_SEQ_LENGTH}_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="experiments/$RUN_NAME"
CACHE_DIR="cache/$RUN_NAME"
[[ -f "$TRAIN_FILE" ]] || { echo "Training file not found: $TRAIN_FILE" >&2; exit 1; }
[[ ! -e "$OUTPUT_DIR" ]] || { echo "Choose a new RUN_NAME: $OUTPUT_DIR already exists" >&2; exit 1; }
mkdir -p "$OUTPUT_DIR" "$CACHE_DIR" logs "runs/$RUN_NAME"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export WSPALIGN_PREWINDOWED=1
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
# Avoid allocator settings associated with the previous NCCL initialization failure.
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
python - <<'PY'
import torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
    raise RuntimeError("This launcher expects exactly two visible CUDA GPUs.")
for i in range(2):
    print(f"Logical GPU {i}: {torch.cuda.get_device_name(i)}")
PY
# Training only: do not reuse the old development set, which may overlap these articles.
python -m torch.distributed.run --standalone --nproc_per_node=2 wspalign/run_spanpred_document_ddp.py \
  --model_type modernbert \
  --model_name_or_path "$INIT_MODEL" \
  --tokenizer_name "$TOKENIZER" \
  --do_train \
  --train_file "$TRAIN_FILE" \
  --output_dir "$OUTPUT_DIR" \
  --data_dir "$CACHE_DIR" \
  --log_dir "runs/$RUN_NAME" \
  --learning_rate "$LEARNING_RATE" \
  --num_train_epochs "$NUM_EPOCHS" \
  --max_steps "$MAX_STEPS" \
  --warmup_steps 0 \
  --per_gpu_train_batch_size "$PER_GPU_BATCH_SIZE" \
  --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
  --max_seq_length "$MAX_SEQ_LENGTH" \
  --max_query_length "$MAX_QUERY_LENGTH" \
  --max_answer_length 158 \
  --doc_stride "${DOC_STRIDE:-512}" \
  --logging_steps "$LOGGING_STEPS" \
  --save_steps "$SAVE_STEPS" \
  --seed 42 \
  --threads 1 \
  --version_2_with_negative \
  2>&1 | tee "logs/$RUN_NAME.log"
