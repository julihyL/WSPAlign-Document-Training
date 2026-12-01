#!/usr/bin/env bash
set -euo pipefail

REPO="/data/hualuo/WSPAlign_ModernBert"
WORK_DIR="/local/scratch/$USER/wspalign_wiki_pseudodoc2048"
MODEL="JulianaLuo/WSPAlign-mmBERT-384-1epoch-lr3e-6"

: "${GPU_IDS:?Set GPU_IDS to the two GPUs allocated to you}"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1

MODE="${MODE:-smoke}"
STEP_ARGS=()

case "$MODE" in
    smoke)
        TRAIN_FILE="$WORK_DIR/train-6langs-pseudodoc2048-smoke.json"
        STEP_ARGS=(--max_steps 20)
        LOGGING_STEPS=5
        SAVE_STEPS=20
        ;;
    full)
        TRAIN_FILE="$WORK_DIR/train-6langs-pseudodoc2048.json"
        LOGGING_STEPS=50
        SAVE_STEPS=500
        ;;
    *)
        echo "MODE must be smoke or full" >&2
        exit 1
        ;;
esac

test -s "$TRAIN_FILE" || { echo "Missing training JSON: $TRAIN_FILE" >&2; exit 1; }

FEATURE_DIR="$WORK_DIR/cache/from384_1epoch_${MODE}"
OUTPUT_DIR="$WORK_DIR/runs/from384_1epoch_${MODE}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$FEATURE_DIR" "$OUTPUT_DIR"
cd "$WORK_DIR"

python -c 'import torch; n = torch.cuda.device_count(); assert n == 2, f"Expected two visible GPUs, found {n}"; print([torch.cuda.get_device_name(i) for i in range(n)])'

echo "Training data: $TRAIN_FILE"
echo "Output: $OUTPUT_DIR"

python -u "$REPO/wspalign/run_spanpred.py" \
    --model_type modernbert \
    --model_name_or_path "$MODEL" \
    --tokenizer_name jhu-clsp/mmBERT-base \
    --do_train \
    --train_file "$TRAIN_FILE" \
    --data_dir "$FEATURE_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --overwrite_output_dir \
    --max_seq_length 2048 \
    --max_query_length 158 \
    --max_answer_length 158 \
    --doc_stride 64 \
    --per_gpu_train_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 3e-6 \
    --num_train_epochs 1 \
    --warmup_steps 0 \
    --save_steps "$SAVE_STEPS" \
    --logging_steps "$LOGGING_STEPS" \
    --version_2_with_negative \
    "${STEP_ARGS[@]}" \
    2>&1 | tee "$OUTPUT_DIR/train.log"
