#!/usr/bin/env bash
set -euo pipefail

# Run from this script's directory. All relative paths are resolved here.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Initialize weights only; start a fresh optimizer and scheduler for this stage.
# INIT_MODEL accepts either a local model directory or a Hugging Face model ID.
INIT_MODEL="${INIT_MODEL:-JulianaLuo/WSPAlign-mmBERT-384-1epoch-lr3e-6}"
MODEL_TYPE="${MODEL_TYPE:-modernbert}"
TOKENIZER_NAME="${TOKENIZER_NAME:-}"
GPU_IDS="${GPU_IDS:-0,1}"
PYTHON_BIN="${PYTHON_BIN:-python}"
PROJECT_DIR="${PROJECT_DIR:-wspalign}"

TRAIN_FILE="${TRAIN_FILE:-data/roen_document_qa_2048_overlap1_checked/train.json}"
TRAIN_REPORT="${TRAIN_REPORT:-${TRAIN_FILE%.json}.report.json}"

# No default evaluation: the original roen_dev.json may overlap training articles.
DO_EVAL="${DO_EVAL:-0}"
DEV_FILE="${DEV_FILE:-}"
DEV_REPORT="${DEV_REPORT:-}"

# Initial pilot settings, not a claim of optimal hyperparameters.
LEARNING_RATE="${LEARNING_RATE:-3e-6}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"
WARMUP_STEPS="${WARMUP_STEPS:-0}"
PER_GPU_BATCH_SIZE="${PER_GPU_BATCH_SIZE:-1}"
PER_GPU_EVAL_BATCH_SIZE="${PER_GPU_EVAL_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-8}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-2048}"
MAX_QUERY_LENGTH="${MAX_QUERY_LENGTH:-1200}"
MAX_ANSWER_LENGTH="${MAX_ANSWER_LENGTH:-158}"

# This legacy converter treats doc_stride as a token step, not sentence overlap.
# Sentence-pair overlap has already been applied by the dataset converter.
DOC_STRIDE="${DOC_STRIDE:-512}"
LOGGING_STEPS="${LOGGING_STEPS:-25}"
SAVE_STEPS="${SAVE_STEPS:-100}"
THREADS="${THREADS:-4}"
SEED="${SEED:-42}"

# Set MAX_STEPS=1 for a one-optimizer-step integration check.
# The flag is added only when requested and supported by the training entry point.
MAX_STEPS="${MAX_STEPS:-}"
DRY_RUN="${DRY_RUN:-0}"
LR_TAG="${LEARNING_RATE//-/_}"
DEFAULT_RUN_NAME="mmbert_roen_doc_${MAX_SEQ_LENGTH}_${NUM_EPOCHS}epoch_lr${LR_TAG}_seed${SEED}"
RUN_NAME="${RUN_NAME:-$DEFAULT_RUN_NAME}"
OUTPUT_DIR="${OUTPUT_DIR:-experiments/$RUN_NAME}"
CACHE_DIR="${CACHE_DIR:-cache/$RUN_NAME}"
LOG_DIR="${LOG_DIR:-runs/$RUN_NAME}"
LOG_ROOT="${LOG_ROOT:-logs}"
LOG_FILE="$LOG_ROOT/$RUN_NAME.log"
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export PYTHONUNBUFFERED=1

if [[ ! -f "$PROJECT_DIR/run_spanpred.py" ]]; then
    echo "ERROR: Training entry point not found: $PROJECT_DIR/run_spanpred.py" >&2
    exit 1
fi
if [[ "$DO_EVAL" != 0 && "$DO_EVAL" != 1 ]]; then
    echo 'ERROR: DO_EVAL must be 0 or 1.' >&2
    exit 1
fi
if [[ "$DO_EVAL" == 1 && ( -z "$DEV_FILE" || -z "$DEV_REPORT" ) ]]; then
    echo 'ERROR: Evaluation requires DEV_FILE and DEV_REPORT from separate articles.' >&2
    exit 1
fi
if [[ -d "$OUTPUT_DIR" ]] && [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "ERROR: Output directory is not empty: $OUTPUT_DIR. Use a new RUN_NAME." >&2
    exit 1
fi

# Validate generated data and conversion budgets without loading torch or models.
"$PYTHON_BIN" - "$TRAIN_FILE" "$TRAIN_REPORT" "$MAX_SEQ_LENGTH" "$MAX_QUERY_LENGTH" \
    "$DOC_STRIDE" "$DO_EVAL" "$DEV_FILE" "$DEV_REPORT" <<'PY'
import json
from pathlib import Path
import sys
train, report, max_seq, max_query, stride, do_eval, dev, dev_report = sys.argv[1:]
max_seq, max_query, stride = int(max_seq), int(max_query), int(stride)
if not (max_seq > max_query > 0 and 0 < stride < max_seq-max_query):
    raise SystemExit('Invalid max_seq_length/max_query_length/doc_stride combination')
if not Path(report).is_file():
    raise SystemExit(f'Conversion report not found: {report}')
info = json.loads(Path(report).read_text(encoding='utf-8'))
lengths = info['observed_lengths']
if lengths['max_query_tokens'] > max_query:
    raise SystemExit('Query budget would truncate this data; increase MAX_QUERY_LENGTH')
if lengths['max_pair_tokens_upper_bound'] > max_seq:
    raise SystemExit('Sequence budget is smaller than the generated inputs')
if info['arguments']['max_seq_length'] != max_seq:
    raise SystemExit('Use the sequence length used for conversion, or regenerate the data')
if set(info['document_ids']) != {1,2,3,4,7,8,9,10}:
    raise SystemExit('Expected training articles 1,2,3,4,7,8,9,10; test articles 5,6 must stay held out')

def validate(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    count = 0
    seen = set()
    for item in data['data']:
        for paragraph in item['paragraphs']:
            for qa in paragraph['qas']:
                if qa['id'] in seen:
                    raise SystemExit(f'Duplicate QA ID: {qa["id"]}')
                seen.add(qa['id'])
                if not qa['is_impossible']:
                    if not qa['answers']:
                        raise SystemExit(f'Missing answer: {qa["id"]}')
                    for answer in qa['answers']:
                        start, end = answer['answer_start'], answer['answer_end']
                        if not (0 <= start < end <= len(paragraph['context'])):
                            raise SystemExit(f'Answer bounds invalid: {qa["id"]}')
                        if paragraph['context'][start:end] != answer['text']:
                            raise SystemExit(f'Answer text mismatch: {qa["id"]}')
                count += 1
    return count
count = validate(train)
if count != info['counts']['qa_records']:
    raise SystemExit('QA count differs from conversion report')
if do_eval == '1':
    evaluation = json.loads(Path(dev_report).read_text(encoding='utf-8'))
    if set(info['document_ids']) & set(evaluation['document_ids']):
        raise SystemExit('Training and development article IDs overlap')
    if evaluation['observed_lengths']['max_query_tokens'] > max_query:
        raise SystemExit('Development queries exceed MAX_QUERY_LENGTH')
    if evaluation['observed_lengths']['max_pair_tokens_upper_bound'] > max_seq:
        raise SystemExit('Development inputs exceed MAX_SEQ_LENGTH')
    validate(dev)
print('Dataset checks passed; QAs:', count)
print('Observed maximum query tokens:', lengths['max_query_tokens'])
print('Observed maximum pair tokens:', lengths['max_pair_tokens_upper_bound'])
print('Context tokenization policy:', info['arguments'].get('context_tokenization','unknown'))
print('Actual feature conversion must preserve Ro-En whitespace units and pre-windowed inputs.')
PY

cmd=(
    "$PYTHON_BIN" "$PROJECT_DIR/run_spanpred.py"
    --model_type "$MODEL_TYPE"
    --model_name_or_path "$INIT_MODEL"
    --do_train
    --train_file "$TRAIN_FILE"
    --learning_rate "$LEARNING_RATE"
    --warmup_steps "$WARMUP_STEPS"
    --num_train_epochs "$NUM_EPOCHS"
    --per_gpu_train_batch_size "$PER_GPU_BATCH_SIZE"
    --per_gpu_eval_batch_size "$PER_GPU_EVAL_BATCH_SIZE"
    --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS"
    --max_seq_length "$MAX_SEQ_LENGTH"
    --max_query_length "$MAX_QUERY_LENGTH"
    --max_answer_length "$MAX_ANSWER_LENGTH"
    --doc_stride "$DOC_STRIDE"
    --n_best_size 10
    --logging_steps "$LOGGING_STEPS"
    --save_steps "$SAVE_STEPS"
    --seed "$SEED"
    --threads "$THREADS"
    --version_2_with_negative
    --data_dir "$CACHE_DIR"
    --output_dir "$OUTPUT_DIR"
    --log_dir "$LOG_DIR"
)
if [[ -n "$TOKENIZER_NAME" ]]; then
    cmd+=(--tokenizer_name "$TOKENIZER_NAME")
fi
if [[ "$DO_EVAL" == 1 ]]; then
    cmd+=(--do_eval --evaluate_during_training --predict_file "$DEV_FILE")
fi
if [[ -n "$MAX_STEPS" ]]; then
    "$PYTHON_BIN" - "$PROJECT_DIR/run_spanpred.py" <<'PY'
from pathlib import Path
import sys
if '--max_steps' not in Path(sys.argv[1]).read_text(encoding='utf-8'):
    raise SystemExit('This run_spanpred.py does not advertise --max_steps; check the entry point')
PY
    cmd+=(--max_steps "$MAX_STEPS")
fi
if [[ "$DRY_RUN" == 1 ]]; then
    printf 'Command: '
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi

# Do not modify the environment here. Activate the working GPU environment first.
"$PYTHON_BIN" - "$PER_GPU_BATCH_SIZE" "$GRADIENT_ACCUMULATION_STEPS" <<'PY'
import sys
import torch
if not torch.cuda.is_available():
    raise SystemExit('CUDA is unavailable. Activate the GPU training environment.')
n = torch.cuda.device_count()
print('Python:', sys.executable)
print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda)
for i in range(n):
    print(f'Logical cuda:{i}: {torch.cuda.get_device_name(i)}')
print('Visible GPUs:', n)
print('Effective batch size:', int(sys.argv[1])*n*int(sys.argv[2]))
PY

mkdir -p "$OUTPUT_DIR" "$CACHE_DIR" "$LOG_DIR" "$LOG_ROOT"
{
    echo "Started: $(date)"
    echo "Host: $(hostname)"
    echo "Initialization weights: $INIT_MODEL"
    echo "Train file: $TRAIN_FILE"
    echo "Evaluation enabled: $DO_EVAL"
    echo "Physical GPU IDs: $GPU_IDS"
    echo "This starts a new fine-tuning stage; optimizer state is not resumed."
    printf 'Command: '
    printf '%q ' "${cmd[@]}"
    printf '\n'
} | tee "$LOG_FILE"
"${cmd[@]}" 2>&1 | tee -a "$LOG_FILE"
echo "Completed: $(date)" | tee -a "$LOG_FILE"
